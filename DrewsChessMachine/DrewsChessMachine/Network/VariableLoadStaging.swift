//
//  VariableLoadStaging.swift
//  DrewsChessMachine
//
//  Where one graph variable's new values wait for an out-of-band load (a
//  weight load into a network, a velocity or fp32-master restore into a
//  trainer): the `MPSNDArray` the CPU writes and the `MPSGraphTensorData`
//  fed to the variable's load placeholder.
//

import Metal
import MetalPerformanceShadersGraph

/// The staging array of one variable's load placeholder, held for the
/// object's life (`resident`) or made for each load and released with it
/// (`perLoad`).
///
/// Why two kinds. Every load path used to keep one staging array per
/// variable for the life of its network or trainer, so a weight load
/// allocates no MPS objects (arena starts and promotions load several
/// networks). That doubles the device memory of each variable it covers,
/// which is noise for convolutions but not for an Engram hash table: at the
/// recommended size (3 heads × 2²¹ rows × 32 = 201,326,592 numbers) a table
/// set is 384 MiB per network in bf16 (768 MiB stored fp32), and the
/// trainer's fp32 velocity and fp32 master load arrays are 768 MiB each.
/// Kept resident, that is one extra table-sized copy per network (champion,
/// trainer, arena candidate, arena champion, a probe or test-set network:
/// 5 × 384 MiB = 1,920 MiB in a bf16 GUI run) plus 1,536 MiB in the
/// trainer — about 3.4 GiB held only to stage loads that happen at arena
/// starts, promotions and saves. A per-load array costs one allocation of
/// the table's size at those moments (small beside writing its hundreds of
/// MiB), and the memory is back as soon as the load's command buffer has
/// completed.
///
/// Every other variable keeps its resident array: its load paths and speed
/// are unchanged. `residency(for:)` is the one rule.
struct VariableLoadStaging {
    /// How long a staging array lives.
    enum Residency: Equatable {
        /// Allocated once, reused by every load.
        case resident
        /// Allocated by each load, released when the load's feeds are.
        case perLoad
    }

    private enum Storage {
        case resident(array: MPSNDArray, feed: MPSGraphTensorData)
        case perLoad(device: MTLDevice, descriptor: MPSNDArrayDescriptor)
    }

    private let storage: Storage
    private let label: String

    /// The staging residency of a variable of plan kind `kind`: per load for
    /// an Engram table, resident for everything else (see the type doc).
    static func residency(for kind: WeightKind) -> Residency {
        switch kind {
        case .embeddingTable:
            return .perLoad
        case .conv, .linear, .bias, .bnAffine, .bnRunningStat, .scalar:
            return .resident
        }
    }

    init(device: MTLDevice, dataType: MPSDataType, shape: [NSNumber], label: String, residency: Residency) {
        let descriptor = MPSNDArrayDescriptor(dataType: dataType, shape: shape)
        self.label = label
        switch residency {
        case .resident:
            let array = MPSNDArray(device: device, descriptor: descriptor)
            array.label = label
            storage = .resident(array: array, feed: MPSGraphTensorData(array))
        case .perLoad:
            storage = .perLoad(device: device, descriptor: descriptor)
        }
    }

    var residency: Residency {
        switch storage {
        case .resident: return .resident
        case .perLoad: return .perLoad
        }
    }

    /// The tensor data to feed the variable's load placeholder, after
    /// `write` has filled its array with the new values. A per-load array
    /// lives as long as the returned tensor data: the caller holds it in the
    /// load's feeds until the load's command buffer has completed, then
    /// drops it. Call on the owner's serial work queue only (a resident
    /// array is shared by every load).
    func feed(writing write: (MPSNDArray) -> Void) -> MPSGraphTensorData {
        switch storage {
        case let .resident(array, feed):
            write(array)
            return feed
        case let .perLoad(device, descriptor):
            let array = MPSNDArray(device: device, descriptor: descriptor)
            array.label = label
            write(array)
            return MPSGraphTensorData(array)
        }
    }
}
