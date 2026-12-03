//
//  EngramHashLayout.swift
//  DrewsChessMachine
//
//  Where each hash head's row index sits in the 64-bit hash words of an
//  Engram branch (`splitmix64_bit_slice`; plan "Hash layout and seeds").
//

import Foundation

/// The bit fields of a branch's hash heads in its 64-bit hash words.
///
/// Heads are packed in order: head h takes the next log2(rows) bits of the
/// current word, starting at bit 0 of word 0; a head that does not fit in the
/// bits the current word has left starts at bit 0 of the next word (a field
/// never straddles two words, so a row index is one shift and one mask of one
/// word). The layout depends only on the row counts, never on the seed or the
/// data, and this is its one definition: the indexer, the `[ENGRAM] config`
/// log line and `--describe-model` all read it.
///
/// Examples: 3 × 2²¹ rows → one word, bits 0–20, 21–41, 42–62. 4 × 2¹⁶ → one
/// word, all 64 bits. 2 × 2²² + 1 × 2²¹ → word 0 holds the two 22-bit heads
/// (44 bits); the 21-bit head does not fit in the 20 bits left and takes bits
/// 0–20 of word 1. 3 × 2³¹ → heads 0 and 1 share word 0 (62 bits), head 2 takes
/// word 1.
struct EngramHashLayout: Equatable, Sendable {
    /// Bits in one hash word.
    static let wordBits = 64

    /// One head's field: bits `bitOffset ..< bitOffset + bitCount` of hash
    /// word `word`.
    struct HeadField: Equatable, Sendable {
        let word: Int
        let bitOffset: Int
        let bitCount: Int
    }

    enum LayoutError: Error, Equatable, CustomStringConvertible {
        /// No heads to lay out.
        case noHeads
        /// Head `head`'s row count is not a power of two of at least 2, so it
        /// has no whole number of row bits (one bit at least).
        case rowCountNotABitField(head: Int, rows: Int)

        var description: String {
            switch self {
            case .noHeads:
                return "an Engram hash layout needs at least one head"
            case .rowCountNotABitField(let head, let rows):
                return "Engram head \(head) has \(rows) rows; a bit-sliced row index needs a power of two of at least 2"
            }
        }
    }

    /// One field per head, in head order.
    let heads: [HeadField]
    /// Hash words the heads use (the last field's word + 1).
    let wordCount: Int

    /// The layout of heads with `rowCounts` rows, in order.
    init(rowCounts: [Int]) throws {
        guard !rowCounts.isEmpty else { throw LayoutError.noHeads }
        var fields: [HeadField] = []
        fields.reserveCapacity(rowCounts.count)
        var word = 0
        var nextBit = 0
        for (head, rows) in rowCounts.enumerated() {
            guard rows >= 2, rows & (rows - 1) == 0 else {
                throw LayoutError.rowCountNotABitField(head: head, rows: rows)
            }
            // A power of two of at least 2 in a 64-bit Int has 1…62 bits, so
            // every field fits in an empty word.
            let bits = rows.trailingZeroBitCount
            if nextBit + bits > Self.wordBits {
                word += 1
                nextBit = 0
            }
            fields.append(HeadField(word: word, bitOffset: nextBit, bitCount: bits))
            nextBit += bits
        }
        heads = fields
        wordCount = word + 1
    }
}
