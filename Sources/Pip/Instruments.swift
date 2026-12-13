import Charts
import SwiftUI

struct Recipe {
  var heads = 4, depth = 1, expansion = 2, seed = 77, warmup = 0, rank = 2
  var norm = "LayerNorm", optimizer = "AdamW", schedule = "Constant"
  var clip = 1.0, decay = 0.01
  var payload: [String: Any] {
    [
      "heads": heads, "depth": depth, "expansion": expansion, "seed": seed, "warmup": warmup,
      "rank": rank,
      "norm": norm, "optimizer": optimizer, "clip": clip, "decay": decay, "schedule": schedule,
    ]
  }
}
struct RecipeControls: View {
  @Binding var recipe: Recipe
  var body: some View {
    DisclosureGroup("Architecture") {
      Stepper("Blocks \(recipe.depth)", value: $recipe.depth, in: 1...4)
      Picker("Heads", selection: $recipe.heads) {
        ForEach([1, 2, 4, 8], id: \.self) { Text("\($0)").tag($0) }
      }
      Picker("MLP expansion", selection: $recipe.expansion) {
        ForEach([1, 2, 4], id: \.self) { Text("\($0)×").tag($0) }
      }
      Picker("Normalization", selection: $recipe.norm) {
        Text("LayerNorm").tag("LayerNorm")
        Text("RMSNorm").tag("RMSNorm")
      }
      Text("More heads split the same width. Extra blocks add new weights.").font(.caption)
    }
    DisclosureGroup("Optimization") {
      Stepper("Seed \(recipe.seed)", value: $recipe.seed, in: 0...999)
      Picker("Optimizer", selection: $recipe.optimizer) {
        Text("SGD").tag("SGD")
        Text("AdamW").tag("AdamW")
      }
      Picker("Schedule", selection: $recipe.schedule) {
        Text("Constant").tag("Constant")
        Text("300-step cosine").tag("Cosine")
      }
      Stepper("Warmup \(recipe.warmup) steps", value: $recipe.warmup, in: 0...100, step: 5)
      Text("Clip norm \(recipe.clip,specifier:"%.1f")")
      Slider(value: $recipe.clip, in: 0.1...5, step: 0.1)
      Text("Weight decay \(recipe.decay,specifier:"%.2f")")
      Slider(value: $recipe.decay, in: 0...0.5, step: 0.01)
      Text("Warmup ramps up the learning rate. Clipping limits a single gradient’s magnitude.")
        .font(.caption)
    }
  }
}
struct Instruments: View {
  let report: Report
  var body: some View {
    if let matrix = report.matrix, let tokens = report.attention {
      Text("Where can each position look?").font(.headline)
      HStack {
        Canvas { context, size in
          let w = size.width / CGFloat(matrix.count)
          let h = size.height / CGFloat(matrix.count)
          for (i, row) in matrix.enumerated() {
            for (j, p) in row.enumerated() {
              let r = CGRect(x: CGFloat(j) * w, y: CGFloat(i) * h, width: w, height: h)
              context.fill(
                Path(r.insetBy(dx: 0.4, dy: 0.4)),
                with: .color(
                  i < j ? .secondary.opacity(0.07) : Color.signal.opacity(0.1 + 0.9 * sqrt(p))))
            }
          }
        }.aspectRatio(1, contentMode: .fit).frame(maxWidth: 330, maxHeight: 330).accessibilityLabel(
          "Causal attention weights")
        VStack(alignment: .leading) {
          Text("↓ Query    → Key").bold()
          Text("Brightness follows attention weight. The pale upper triangle is masked.").font(
            .caption)
          DisclosureGroup("All positions and weights") {
            ForEach(tokens.indices, id: \.self) { i in
              Text(
                "\(i) \(tokens[i].piece.debugDescription)   "
                  + matrix[i].map { String(format: "%.3f", $0) }.joined(separator: " ")
              ).font(.caption.monospaced())
            }
          }
        }
      }
    }
    if let lens = report.lens {
      Text("Read the final prediction after each layer").font(.headline)
      Text(
        "The logit lens applies the final normalization and output projection early. Follow the eventual winner’s score alongside the strongest token at each depth."
      )
      Chart(lens, id: \.layer) { row in
        LineMark(x: .value("Layer", row.layer), y: .value("Winner logit", row.logit)).symbol(
          .circle)
      }.chartXAxisLabel("Layer").chartYAxisLabel("Logit").frame(height: 130)
      DisclosureGroup("Top token, probability and vector norms") {
        ForEach(lens, id: \.layer) { row in
          Text(
            "\(row.layer)   \(row.piece.debugDescription)  \(row.probability,format:.percent.precision(.fractionLength(2)))   residual \(row.residual,specifier:"%.2f")   MLP \(row.mlp,specifier:"%.2f")"
          ).font(.caption.monospaced())
        }
      }
    }
    if let d = report.diagnostics {
      DisclosureGroup("Gradient norm and applied learning rate") {
        ForEach(1...2, id: \.self) { j in
          Chart {
            ForEach(d.indices, id: \.self) { i in
              LineMark(x: .value("Step", d[i][0]), y: .value("Value", d[i][j]))
            }
          }.chartYAxisLabel(j == 1 ? "Before clip" : "Rate").frame(height: 116)
        }
      }
    }
    if let series = report.trajectory {
      Chart {
        ForEach(series.indices, id: \.self) { i in
          let row = series[i]
          LineMark(x: .value("Step", row.step), y: .value("Accuracy", row.accuracy))
            .foregroundStyle(by: .value("Policy", row.method))
        }
      }.chartYScale(domain: 0...1).chartXAxisLabel("Updates").chartYAxisLabel("Validation accuracy")
        .frame(height: 200)
    }
  }
}
