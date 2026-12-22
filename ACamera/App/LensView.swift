import SwiftUI
import Vision
import VisionKit

struct LensPhoto: Identifiable {
    let id = UUID()
    let image: UIImage
}

/// What Apple's on-device models can tell about a picture. Nothing leaves the phone here.
struct LensFindings: Sendable {
    var labels: [String] = []
    var lines: [String] = []
    var links: [URL] = []
    var barcodes: [String] = []
    var isEmpty: Bool { labels.isEmpty && lines.isEmpty && links.isEmpty && barcodes.isEmpty }

    static func analyze(_ image: CGImage) async throws -> LensFindings {
        try await Task.detached(priority: .userInitiated) {
            let text = VNRecognizeTextRequest(), codes = VNDetectBarcodesRequest(), classes = VNClassifyImageRequest()
            text.recognitionLevel = .accurate
            text.automaticallyDetectsLanguage = true
            try VNImageRequestHandler(cgImage: image, options: [:]).perform([text, codes, classes])

            var found = LensFindings()
            found.labels = (classes.results ?? [])
                .filter { $0.hasMinimumRecall(0.01, forPrecision: 0.9) }
                .sorted { $0.confidence > $1.confidence }
                .prefix(4).map { $0.identifier.replacingOccurrences(of: "_", with: " ").capitalized }
            // biggest text first: on a package that is usually the brand and the product name
            found.lines = (text.results ?? [])
                .sorted { $0.boundingBox.height > $1.boundingBox.height }
                .compactMap { $0.topCandidates(1).first }
                .filter { $0.confidence > 0.4 && $0.string.count > 1 }
                .prefix(8).map(\.string)
            for code in codes.results ?? [] {
                guard let value = code.payloadStringValue else { continue }
                if [.ean13, .ean8, .upce].contains(code.symbology) {
                    if !found.barcodes.contains(value) { found.barcodes.append(value) }
                } else if let url = URL(string: value), ["http", "https"].contains(url.scheme?.lowercased()), !found.links.contains(url) {
                    found.links.append(url)
                }
            }
            return found
        }.value
    }
}

/// Open Food Facts and its sister databases (beauty, pet food, general products): free and open data, ODbL licence.
enum ProductLookup {
    struct Product: Decodable, Sendable {
        let product_name: String?
        let brands: String?
        let quantity: String?
        var title: String { [brands?.split(separator: ",").first.map(String.init), product_name].compactMap { $0 }.filter { !$0.isEmpty }.joined(separator: " ") }
    }
    private struct Reply: Decodable { let product: Product? }

    static func find(_ barcode: String) async throws -> Product? {
        guard barcode.allSatisfy({ $0.isASCII && $0.isNumber }),
              let url = URL(string: "https://world.openfoodfacts.org/api/v2/product/\(barcode).json?fields=product_name,brands,quantity&product_type=all") else { return nil }
        var request = URLRequest(url: url, timeoutInterval: 12)
        request.setValue("ACamera/1.0", forHTTPHeaderField: "User-Agent")
        let (data, response) = try await URLSession.shared.data(for: request)
        let code = (response as? HTTPURLResponse)?.statusCode ?? 0
        if code == 404 { return nil }
        guard code == 200 else { throw URLError(.badServerResponse) }
        guard let product = try JSONDecoder().decode(Reply.self, from: data).product, !product.title.isEmpty else { return nil }
        return product
    }
}

struct LensView: View {
    let photo: LensPhoto
    @Environment(\.dismiss) private var dismiss
    @Environment(\.openURL) private var openURL
    @State private var findings: LensFindings?
    @State private var problem: String?

    var body: some View {
        NavigationStack {
            List {
                Section {
                    LookUpImage(image: photo.image).frame(height: 300).listRowInsets(EdgeInsets())
                } footer: { Text("Press and hold text or a subject to use it. If the ⓘ button appears, tap it to look up plants, animals, landmarks and more.") }

                if let findings {
                    if findings.isEmpty {
                        Text("Nothing recognised. Try getting closer, or include the label or barcode.").foregroundStyle(.secondary)
                    }
                    if !findings.barcodes.isEmpty {
                        Section {
                            ForEach(findings.barcodes, id: \.self) { BarcodeRow(code: $0, search: search) }
                        } header: { Text("Barcode") } footer: { Text("Look Up sends only the barcode number to Open Food Facts, a free open database.") }
                    }
                    if !findings.links.isEmpty {
                        Section("QR code") { ForEach(findings.links, id: \.self) { url in Link(url.absoluteString, destination: url) } }
                    }
                    if !findings.lines.isEmpty {
                        Section("Text") {
                            if findings.lines.count > 1 { searchRow(findings.lines.prefix(3).joined(separator: " ")) }
                            ForEach(Array(findings.lines.enumerated()), id: \.offset) { searchRow($0.element) }
                        }
                    }
                    if !findings.labels.isEmpty {
                        Section("Looks like") { ForEach(findings.labels, id: \.self) { searchRow($0) } }
                    }
                } else if let problem {
                    Text(problem).foregroundStyle(.secondary)
                } else {
                    HStack(spacing: 12) { ProgressView(); Text("Looking…") }
                }

                Section {
                    ShareLink(item: Image(uiImage: photo.image), preview: SharePreview("Photo", image: Image(uiImage: photo.image))) {
                        Label("Share to another app", systemImage: "square.and.arrow.up")
                    }
                } footer: { Text("For an exact product match, share the photo to an app with visual search, such as Google.") }
            }
            .navigationTitle("Lens")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar { ToolbarItem(placement: .confirmationAction) { Button("Done") { dismiss() } } }
        }
        .task {
            guard findings == nil, let image = photo.image.cgImage else { return }
            do { findings = try await LensFindings.analyze(image) } catch { problem = error.localizedDescription }
        }
    }

    private func searchRow(_ text: String) -> some View {
        Button { search(text) } label: { Label(text, systemImage: "magnifyingglass").lineLimit(2) }
            .accessibilityHint("Searches the web")
    }

    private func search(_ text: String) {
        var parts = URLComponents(string: "https://www.google.com/search")!
        parts.queryItems = [URLQueryItem(name: "q", value: text)]
        if let url = parts.url { openURL(url) }
    }
}

private struct BarcodeRow: View {
    let code: String
    let search: (String) -> Void
    private enum Phase { case idle, loading, found(ProductLookup.Product), missing, failed }
    @State private var phase = Phase.idle

    var body: some View {
        switch phase {
        case .idle:
            Button { Task { await find() } } label: { Label("Look Up \(code)", systemImage: "barcode.viewfinder") }
        case .loading:
            HStack(spacing: 12) { ProgressView(); Text(code) }
        case .found(let product):
            Button { search(product.title) } label: {
                VStack(alignment: .leading, spacing: 2) {
                    Text(product.title).font(.headline)
                    if let quantity = product.quantity, !quantity.isEmpty { Text(quantity).font(.subheadline).foregroundStyle(.secondary) }
                }
            }
            .accessibilityHint("Searches the web")
        case .missing:
            Button { search(code) } label: { Label("Not in the database. Search the web for \(code)", systemImage: "magnifyingglass") }
        case .failed:
            Button { Task { await find() } } label: { Label("Couldn't reach the database. Try again", systemImage: "arrow.clockwise") }
        }
    }

    private func find() async {
        phase = .loading
        do { phase = try await ProductLookup.find(code).map { .found($0) } ?? .missing } catch { phase = .failed }
    }
}

/// Apple's Live Text and Visual Look Up on top of the photo.
private struct LookUpImage: UIViewRepresentable {
    let image: UIImage

    @MainActor final class Coordinator {
        let interaction = ImageAnalysisInteraction()
        var task: Task<Void, Never>?
        deinit { task?.cancel() }
    }
    @MainActor func makeCoordinator() -> Coordinator { Coordinator() }

    func makeUIView(context: Context) -> UIImageView {
        let view = UIImageView(image: image)
        view.contentMode = .scaleAspectFit
        view.isUserInteractionEnabled = true
        view.setContentCompressionResistancePriority(.defaultLow, for: .horizontal)
        view.setContentCompressionResistancePriority(.defaultLow, for: .vertical)
        guard ImageAnalyzer.isSupported else { return view }
        let interaction = context.coordinator.interaction, image = image
        interaction.preferredInteractionTypes = [.automatic, .visualLookUp]
        view.addInteraction(interaction)
        context.coordinator.task = Task { @MainActor in
            let types: ImageAnalyzer.AnalysisTypes = [.text, .machineReadableCode, .visualLookUp]
            if let analysis = try? await ImageAnalyzer().analyze(image, configuration: ImageAnalyzer.Configuration(types)) {
                interaction.analysis = analysis
            }
        }
        return view
    }

    func updateUIView(_ view: UIImageView, context: Context) {}
}
