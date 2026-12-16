import SwiftUI

/// The piece a board click places, and the side to move.
struct PositionMicroscopePaletteView: View {
    @Bindable var cards: AblationCardModel

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Picker("Place", selection: $cards.palettePiece) {
                Text("Empty square").tag(Piece?.none)
                ForEach(Self.pieces, id: \.self) { piece in
                    Text(Self.name(piece)).tag(Piece?.some(piece))
                }
            }
            .frame(width: 320)
            Picker("To move", selection: $cards.sideToMove) {
                Text("White").tag(PieceColor.white)
                Text("Black").tag(PieceColor.black)
            }
            .pickerStyle(.segmented)
            .frame(width: 220)
        }
    }

    static let pieces: [Piece] = [PieceColor.white, .black].flatMap { color in
        [PieceType.king, .queen, .rook, .bishop, .knight, .pawn].map { Piece(type: $0, color: color) }
    }

    static func name(_ piece: Piece) -> String {
        let color = piece.color == .white ? "White" : "Black"
        switch piece.type {
        case .king: return "\(color) king"
        case .queen: return "\(color) queen"
        case .rook: return "\(color) rook"
        case .bishop: return "\(color) bishop"
        case .knight: return "\(color) knight"
        case .pawn: return "\(color) pawn"
        }
    }
}
