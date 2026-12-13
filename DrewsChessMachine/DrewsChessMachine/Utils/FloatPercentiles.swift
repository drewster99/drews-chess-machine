import Foundation

/// Exact percentiles of a `[Float]` in bounded memory: the same numbers as
/// sorting the values as `Double` and interpolating
/// (`NetworkWeightAnalyzer.percentile(p:sortedAscending:)`), without the
/// sorted copy.
///
/// **Why.** The weight analyzer and the numerics audit took percentiles by
/// sorting a `Double` copy of every tensor. An Engram table of 2²⁰ rows × 32
/// is 33.5M values, a 256 MB `Double` copy per table and an O(n log n) sort;
/// a model with several such tables made one analysis GB-scale. This finds
/// each needed order statistic by a two-pass radix selection over an
/// order-preserving 32-bit key of the value: the first pass counts the keys'
/// high 16 bits, which locates every needed rank's bucket; the second counts
/// the low 16 bits inside only those buckets. Memory is one 65,536-entry
/// count table plus one per distinct bucket a rank falls in (at most two per
/// percentile), whatever the tensor's size; time is two linear passes.
enum FloatPercentiles {
    /// How a value enters the order: as it is, or by magnitude.
    enum Transform: Sendable {
        case identity
        case absoluteValue
    }

    /// The `percentiles` (0…100) of `values` under `transform`, interpolated
    /// between neighbouring order statistics exactly as
    /// `NetworkWeightAnalyzer.percentile(p:sortedAscending:)` does. Empty
    /// `values` give 0 for every percentile, as that function does.
    static func percentiles(of values: [Float], _ percentiles: [Double], transform: Transform = .identity) -> [Double] {
        let count = values.count
        guard count > 0 else { return percentiles.map { _ in 0 } }
        let positions = percentiles.map { ($0 / 100.0) * Double(count - 1) }
        var ranks = Set<Int>()
        for position in positions {
            ranks.insert(Int(position.rounded(.down)))
            ranks.insert(Int(position.rounded(.up)))
        }
        let orderStatistics = self.orderStatistics(of: values, ranks: ranks, transform: transform)
        return positions.map { position in
            let low = Int(position.rounded(.down))
            let high = Int(position.rounded(.up))
            guard let lowValue = orderStatistics[low], let highValue = orderStatistics[high] else {
                preconditionFailure("every interpolation rank was selected")
            }
            if low == high { return lowValue }
            let weight = position - Double(low)
            return lowValue * (1.0 - weight) + highValue * weight
        }
    }

    /// The values at the 0-based ascending `ranks`, as `Double`.
    static func orderStatistics(of values: [Float], ranks: Set<Int>, transform: Transform) -> [Int: Double] {
        let bucketCount = 1 << 16
        var highCounts = [Int](repeating: 0, count: bucketCount)
        values.withUnsafeBufferPointer { buffer in
            for value in buffer {
                highCounts[Int(orderKey(value, transform) >> 16)] += 1
            }
        }
        // Each rank's high bucket and its rank among that bucket's values.
        var cumulative = [Int](repeating: 0, count: bucketCount + 1)
        for bucket in 0..<bucketCount { cumulative[bucket + 1] = cumulative[bucket] + highCounts[bucket] }
        var placements: [Int: (bucket: Int, rankInBucket: Int)] = [:]
        for rank in ranks {
            precondition(rank >= 0 && rank < values.count, "rank \(rank) outside 0..<\(values.count)")
            // The last bucket whose start is at or below `rank`.
            var low = 0
            var high = bucketCount - 1
            while low < high {
                let middle = (low + high + 1) / 2
                if cumulative[middle] <= rank { low = middle } else { high = middle - 1 }
            }
            placements[rank] = (low, rank - cumulative[low])
        }
        // Second pass: low-bit counts for the needed buckets only, each in
        // its own slot (`slotOfBucket` is -1 for a bucket no rank falls in).
        let neededBuckets = Array(Set(placements.values.map(\.bucket)))
        var slotOfBucket = [Int](repeating: -1, count: bucketCount)
        for (slot, bucket) in neededBuckets.enumerated() { slotOfBucket[bucket] = slot }
        var lowCountsBySlot = [[Int]](repeating: [Int](repeating: 0, count: bucketCount), count: neededBuckets.count)
        values.withUnsafeBufferPointer { buffer in
            for value in buffer {
                let key = orderKey(value, transform)
                let slot = slotOfBucket[Int(key >> 16)]
                guard slot >= 0 else { continue }
                lowCountsBySlot[slot][Int(key & 0xFFFF)] += 1
            }
        }
        var result: [Int: Double] = [:]
        for (rank, placement) in placements {
            let lowCounts = lowCountsBySlot[slotOfBucket[placement.bucket]]
            var seen = 0
            for lowBits in 0..<bucketCount {
                seen += lowCounts[lowBits]
                if seen > placement.rankInBucket {
                    let key = UInt32(placement.bucket) << 16 | UInt32(lowBits)
                    result[rank] = Double(value(ofOrderKey: key))
                    break
                }
            }
        }
        return result
    }

    /// A 32-bit key whose unsigned order is the value's numeric order
    /// (negative values: all bits flipped; others: the sign bit set).
    @inline(__always)
    static func orderKey(_ value: Float, _ transform: Transform) -> UInt32 {
        let v = transform == .absoluteValue ? abs(value) : value
        let bits = v.bitPattern
        return bits & 0x8000_0000 != 0 ? ~bits : bits | 0x8000_0000
    }

    @inline(__always)
    static func value(ofOrderKey key: UInt32) -> Float {
        Float(bitPattern: key & 0x8000_0000 != 0 ? key & 0x7FFF_FFFF : ~key)
    }
}
