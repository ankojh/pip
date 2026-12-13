import Engine
import SwiftUI

struct SamplingControls: View {
  @EnvironmentObject var lab: Lab
  var body: some View {
    DisclosureGroup("Sampling & probabilities") {
      VStack(alignment: .leading, spacing: 10) {
        Stepper(
          "Random seed  \(lab.settings.sampler.seed)", value: $lab.settings.sampler.seed,
          in: 0...1_000_000)
        Text(
          "Repeat with the same seed to isolate another setting. Greedy generation ignores sampling filters."
        ).font(.caption)
        Group {
          Stepper(
            lab.settings.sampler.topK == 0
              ? "Top K · all tokens" : "Top K · \(lab.settings.sampler.topK) candidates",
            value: $lab.settings.sampler.topK, in: 0...500)
          Text("Top P · retain \(lab.settings.sampler.topP,format:.percent) of mass")
          Slider(value: $lab.settings.sampler.topP, in: 0.01...1, step: 0.01).accessibilityLabel(
            "Nucleus probability")
          Text("Min P · \(lab.settings.sampler.minP,format:.percent) of best token")
          Slider(value: $lab.settings.sampler.minP, in: 0...1, step: 0.01).accessibilityLabel(
            "Relative probability cutoff")
        }.disabled(lab.settings.temperature == 0)
        Text("Repetition penalty  \(lab.settings.sampler.penalty,specifier:"%.2f")")
        Slider(value: $lab.settings.sampler.penalty, in: 0.5...2, step: 0.05).accessibilityLabel(
          "Repetition penalty")
        Text("Above 1 reduces recent tokens’ scores. Watch for broken JSON punctuation.").font(
          .caption)
        Toggle("Record top 5 at each step", isOn: $lab.settings.sampler.trace)
        Text("First 64 positions. Recording adds latency.").font(.caption)
        Button("Reset sampling") { lab.settings.sampler = Sampling() }
      }
    }
  }
}
struct TokenLens: View {
  let answer: Prediction
  @State private var step = 0
  var body: some View {
    if let rows = answer.trace, !rows.isEmpty, rows.indices.contains(step),
      answer.pieces.indices.contains(step)
    {
      DisclosureGroup("Why this token?") {
        VStack(alignment: .leading, spacing: 8) {
          Text(
            "After repetition penalty, before grammar, filters and temperature. Bar length shows probability."
          ).font(.caption)
          Stepper("Position \(step+1) of \(rows.count)", value: $step, in: 0...(rows.count - 1))
          Text(answer.pieces.prefix(step).joined()).foregroundStyle(.secondary)
            + Text(answer.pieces[step].debugDescription).bold().foregroundColor(.signal)
          ForEach(rows[step], id: \.id) { v in
            HStack {
              Text(v.piece.debugDescription).lineLimit(1).frame(width: 74, alignment: .leading)
              ProgressView(value: min(1, v.probability))
              Text(v.probability, format: .percent.precision(.fractionLength(2))).monospacedDigit()
            }.foregroundStyle(answer.outputs[step] == v.id ? Color.signal : Color.primary)
          }
          Text(
            "Selected ID \(answer.outputs[step]) · top five mass \(rows[step].reduce(0){$0+$1.probability},format:.percent)"
          ).font(.caption)
        }
      }
    }
    if let shape = answer.tensorShape, !shape.isEmpty {
      Text("Pixel tensor  " + shape.map(String.init).joined(separator: " × ")).font(
        .caption.monospaced())
    }
  }
}
