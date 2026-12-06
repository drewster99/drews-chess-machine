import SwiftUI

/// The Engram editor's captions: explanatory text secondary, a field that
/// blocks Build in the screen's warning color (`BuildNewModelView` uses the
/// same orange for its validation readout).
enum EngramEditorStyle {
    static let captionFont: Font = .caption
    static let captionColor: Color = .secondary
    static let errorColor: Color = .orange
    /// The width of a numeric field beside a picker in a head row.
    static let headWidthFieldWidth: CGFloat = 70
}
