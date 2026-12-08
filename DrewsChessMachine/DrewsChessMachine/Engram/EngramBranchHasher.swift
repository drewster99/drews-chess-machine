//
//  EngramBranchHasher.swift
//  DrewsChessMachine
//
//  The seeded `splitmix64_bit_slice` hash of one feature set of an Engram
//  branch: a square's 64-bit key → one row index per hash head of that set (plan
//  `documentation/plans-active/ENGRAM_MEMORY_PLAN.md`, "Hash layout and
//  seeds").
//

import Foundation

/// Turns a branch's keys into row indices: hash word w of a key is
/// `DCMSplitMix64.mix(key ^ wordSeed(w))`, and head h's row index is its bit
/// field of its word (`EngramHashLayout`).
///
/// This is the one implementation of the algorithm. The indexer that feeds
/// the network uses it (through the per-head word / shift / mask it exposes),
/// and so must anything later that needs a key's rows (tools, logs), so two
/// readers can never disagree about which row a pattern lands in.
///
/// Word seeds. Each word is SplitMix64 of the key XOR its own seed, so the
/// words of one key are independent hashes and a head in word 1 is not a
/// shifted copy of a head in word 0. `wordSeed(w) = childSeed(seed,
/// "engram.hash.word/<w>")`, the app's one seed derivation, so a seed and a
/// word number fix the word on every machine.
///
/// Seed 0 is the unseeded layout of the frequency analysis: word 0 is
/// `DCMSplitMix64.mix(key)` exactly (`wordSeed(0) = 0`), so a branch with seed
/// 0 puts every pattern in the row `EngramRowHash` put it in, and the
/// analysis's collision and capacity numbers describe that branch. Words ≥ 1
/// at seed 0 still use `childSeed(0, "engram.hash.word/<w>")` — the analysis
/// never had a second word, so there is nothing to reproduce, and those seeds
/// are as unrelated to word 0's as any other seed's words are (a fixed zero
/// for every word would make all words of a key equal).
struct EngramBranchHasher: Sendable, Equatable {
    /// Where head h's row index is: `(words[word] >> shift) & mask`.
    struct HeadExtraction: Sendable, Equatable {
        let word: Int
        let shift: UInt64
        let mask: UInt64
    }

    enum HasherError: Error, Equatable, CustomStringConvertible {
        /// A head's row index would not fit in the Int32 indices MPSGraph
        /// gathers with (`EngramHashAlgorithm.maximumRows`).
        case rowIndexWiderThanInt32(head: Int, bits: Int)
        /// The heads have no bit layout (`EngramHashLayout.LayoutError`).
        case layout(EngramHashLayout.LayoutError)
        /// The architecture file left the seed out and no creation path has
        /// derived it yet (`EngramHashSeed.derivedFromModelInitSeed`).
        case seedNotResolved

        var description: String {
            switch self {
            case .rowIndexWiderThanInt32(let head, let bits):
                return "Engram head \(head) needs \(bits) row-index bits; a gather index is Int32, so at most 31"
            case .layout(let error):
                return error.description
            case .seedNotResolved:
                return "the Engram hash seed is still to be derived from the model's init seed; "
                    + "a network is built only from an architecture that states it"
            }
        }
    }

    /// Name prefix of the word seeds under the branch's hash seed.
    static let wordSeedStreamPrefix = "engram.hash.word/"

    /// The branch's hash seed (`EngramHash.seed`).
    let seed: UInt64
    /// One seed per hash word, `wordSeed(branchSeed: seed, word: w)`.
    let wordSeeds: [UInt64]
    /// One extraction per head, in head order.
    let heads: [HeadExtraction]

    init(hash: EngramHash) throws {
        switch hash.algorithm {
        case .splitmix64BitSlice:
            break
        }
        guard case .stated(let statedSeed) = hash.seed else {
            throw HasherError.seedNotResolved
        }
        let layout: EngramHashLayout
        do {
            layout = try hash.layout()
        } catch let error as EngramHashLayout.LayoutError {
            throw HasherError.layout(error)
        }
        var extractions: [HeadExtraction] = []
        extractions.reserveCapacity(layout.heads.count)
        for (head, field) in layout.heads.enumerated() {
            guard field.bitCount <= Int32.bitWidth - 1 else {
                throw HasherError.rowIndexWiderThanInt32(head: head, bits: field.bitCount)
            }
            extractions.append(HeadExtraction(
                word: field.word, shift: UInt64(field.bitOffset), mask: (UInt64(1) << UInt64(field.bitCount)) - 1))
        }
        seed = statedSeed
        wordSeeds = (0..<layout.wordCount).map { Self.wordSeed(branchSeed: statedSeed, word: $0) }
        heads = extractions
    }

    /// The seed XORed into a key before word `word` is mixed. See the type
    /// doc for why seed 0's word 0 is 0.
    static func wordSeed(branchSeed: UInt64, word: Int) -> UInt64 {
        if branchSeed == 0 && word == 0 { return 0 }
        return DCMRandomStreams.childSeed(parent: branchSeed, name: "\(wordSeedStreamPrefix)\(word)")
    }

    /// The hash seed of a new branch named `branchName` of a model whose init
    /// seed is `initSeed`: `childSeed(initSeed, "engram/<name>/hash")`, for a
    /// branch whose architecture file left its seed out, filled in by the
    /// creation path (`NetworkArchitecture.resolvingEngramHashSeeds(initSeed:)`)
    /// and written into the model's architecture, so loaders never need the
    /// init seed. A seed the file states (0 included) is kept as it is.
    static func branchSeed(initSeed: UInt64, branchName: String) -> UInt64 {
        DCMRandomStreams.childSeed(parent: initSeed, name: "engram/\(branchName)/hash")
    }

    /// The hash seed of feature set `featureSet` of a new branch named
    /// `branchName` (owner decision M3, 2026-12-05): `patch3x3_square` keeps
    /// `branchSeed(initSeed:branchName:)`, the seed every branch derived
    /// before a branch could read several sets — so an existing branch, and
    /// a `patch3x3_square` set beside new ones, gets the rows it always got;
    /// any other set `childSeed(initSeed, "engram/<branch>/<feature set>/hash")`.
    /// A branch never reads one set twice (`validate()`), so its sets' seeds
    /// differ.
    static func hashSeed(initSeed: UInt64, branchName: String, featureSet: EngramBranchFeatureSet) -> UInt64 {
        switch featureSet {
        case .patch3x3Square:
            return branchSeed(initSeed: initSeed, branchName: branchName)
        case .patch3x3PawnWindow5x5, .patch3x3KnightSquares, .rayRank, .rayFile, .rayDiagonal, .rayAntidiagonal:
            return DCMRandomStreams.childSeed(parent: initSeed, name: "engram/\(branchName)/\(featureSet.rawValue)/hash")
        }
    }

    // The two steps of the algorithm, each written once. `EngramIndexer`'s
    // batch kernel keeps its own flat seed and extraction buffers (one word
    // computed once per square, shared by every head that reads it) but calls
    // these two functions for the arithmetic, so the rows the network reads
    // and the rows `rows(ofKey:)` reports cannot drift apart.

    /// The hash word of `key` under word seed `wordSeed`.
    @inline(__always)
    static func hashWord(ofKey key: UInt64, wordSeed: UInt64) -> UInt64 {
        DCMSplitMix64.mix(key ^ wordSeed)
    }

    /// A head's row index: its bit field (`shift`, `mask`) of its word.
    @inline(__always)
    static func row(ofWord word: UInt64, shift: UInt64, mask: UInt64) -> UInt64 {
        (word >> shift) & mask
    }

    /// Hash word `word` of `key`.
    @inline(__always)
    func word(_ word: Int, ofKey key: UInt64) -> UInt64 {
        Self.hashWord(ofKey: key, wordSeed: wordSeeds[word])
    }

    /// Every head's row index for `key`, in head order. Allocates; for tools
    /// and tests — the indexer extracts from its own word buffer.
    func rows(ofKey key: UInt64) -> [Int] {
        let words = wordSeeds.indices.map { word($0, ofKey: key) }
        return heads.map { Int(Self.row(ofWord: words[$0.word], shift: $0.shift, mask: $0.mask)) }
    }
}
