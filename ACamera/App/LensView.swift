import SafariServices
import SwiftUI

struct LensPhoto: Identifiable {
    let id = UUID()
    let image: UIImage
}

struct WebPage: Identifiable, Equatable {
    let url: URL
    var id: URL { url }

    static func search(_ text: String) -> WebPage? {
        var parts = URLComponents(string: "https://www.google.com/search")!
        parts.queryItems = [URLQueryItem(name: "q", value: text)]
        return parts.url.map { WebPage(url: $0) }
    }
}

/// Web pages open on top of the camera instead of leaving the app.
struct WebView: UIViewControllerRepresentable {
    let page: WebPage
    func makeUIViewController(context: Context) -> SFSafariViewController { SFSafariViewController(url: page.url) }
    func updateUIViewController(_ controller: SFSafariViewController, context: Context) {}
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
        request.setValue("ANcamera/1.0", forHTTPHeaderField: "User-Agent")
        let (data, response) = try await URLSession.shared.data(for: request)
        let code = (response as? HTTPURLResponse)?.statusCode ?? 0
        if code == 404 { return nil }
        guard code == 200 else { throw URLError(.badServerResponse) }
        guard let product = try JSONDecoder().decode(Reply.self, from: data).product, !product.title.isEmpty else { return nil }
        return product
    }
}

/// Frames around what the live viewfinder recognised, like the QR scanner in Apple's Camera.
struct LensMarks: View {
    let results: [LensResult]

    var body: some View {
        GeometryReader { area in
            ForEach(results.filter { !$0.box.isEmpty }) { result in
                let box = result.box, text = result.kind == .text
                RoundedRectangle(cornerRadius: text ? 5 : 10)
                    .stroke(text ? Color.white.opacity(0.7) : .yellow, lineWidth: text ? 1.5 : 3)
                    .frame(width: box.width * area.size.width + 10, height: box.height * area.size.height + 10)
                    .position(x: box.midX * area.size.width, y: box.midY * area.size.height)
                    .animation(.linear(duration: 0.15), value: box)
                    .transition(.opacity)
            }
        }
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }
}

/// The results as a row of buttons, the same in the viewfinder and in the photo viewer.
struct LensChips: View {
    let results: [LensResult]
    let open: (WebPage) -> Void

    var body: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) { ForEach(results) { LensChip(result: $0, open: open) } }.padding(.horizontal, 14)
        }
        .scrollBounceBehavior(.basedOnSize, axes: .horizontal)
        .fixedSize(horizontal: false, vertical: true)
    }
}

private struct LensChip: View {
    let result: LensResult
    let open: (WebPage) -> Void
    private enum Lookup { case idle, loading, found(String), missing, failed }
    @State private var lookup = Lookup.idle
    @State private var copied = false

    var body: some View {
        let main = result.kind == .link || result.kind == .barcode
        Button(action: act) {
            HStack(spacing: 8) {
                if case .loading = lookup { ProgressView().controlSize(.small).tint(.black) } else { Image(systemName: icon) }
                Text(title).lineLimit(1)
            }
            .font(.subheadline.weight(.semibold))
            .foregroundStyle(main ? .black : .white)
            .padding(.horizontal, 14).frame(minHeight: 44)
            .background(main ? AnyShapeStyle(Color.yellow) : AnyShapeStyle(.ultraThinMaterial), in: Capsule())
        }
        .accessibilityHint(hint)
    }

    private var icon: String {
        switch result.kind {
        case .link: "safari"
        case .barcode: "barcode"
        case .code: copied ? "checkmark" : "doc.on.doc"
        case .text: "magnifyingglass"
        case .label: "sparkles"
        }
    }

    private var title: String {
        switch result.kind {
        case .link:
            // the end of a web address says who owns it, so shorten it from the front
            let host = URL(string: result.value)?.host ?? result.value
            return String(host.suffix(34))
        case .barcode:
            switch lookup {
            case .idle, .loading: return "Look up \(result.value)"
            case .found(let name): return Self.short(name)
            case .missing: return "Search \(result.value)"
            case .failed: return "No connection. Try again"
            }
        case .code: return copied ? "Copied" : Self.short(result.value)
        case .text, .label: return Self.short(result.value)
        }
    }

    private var hint: String {
        switch result.kind {
        case .link: "Opens the page"
        case .barcode: "Sends only the barcode number to Open Food Facts, a free database"
        case .code: "Copies the text"
        case .text, .label: "Searches the web"
        }
    }

    private static func short(_ text: String) -> String { text.count > 34 ? String(text.prefix(33)) + "…" : text }

    private func act() {
        switch result.kind {
        case .link: if let url = URL(string: result.value) { open(WebPage(url: url)) }
        case .code: UIPasteboard.general.string = result.value; copied = true
        case .text, .label: search(result.value)
        case .barcode:
            switch lookup {
            case .loading: break
            case .found(let name): search(name)
            case .missing: search(result.value)
            case .idle, .failed:
                lookup = .loading
                Task {
                    do { lookup = try await ProductLookup.find(result.value).map { .found($0.title) } ?? .missing } catch { lookup = .failed }
                }
            }
        }
    }

    private func search(_ text: String) { if let page = WebPage.search(text) { open(page) } }
}

/// Looks through a finished picture and shows what it found.
struct LensResultsBar: View {
    let image: UIImage
    let open: (WebPage) -> Void
    @State private var results: [LensResult]?

    var body: some View {
        Group {
            if let results {
                if results.isEmpty { LensNote("Nothing recognised. Try getting closer.") } else { LensChips(results: results, open: open) }
            } else {
                HStack(spacing: 8) { ProgressView().tint(.white); LensNote("Looking…") }
            }
        }
        .task {
            guard results == nil else { return }
            guard let picture = image.cgImage else { results = []; return }
            results = (try? await LensFinder.find(in: picture)) ?? []
        }
    }
}

struct LensNote: View {
    let text: String
    init(_ text: String) { self.text = text }
    var body: some View {
        Text(text).font(.subheadline.weight(.medium)).foregroundStyle(.white)
            .padding(.horizontal, 14).padding(.vertical, 8).background(.ultraThinMaterial, in: Capsule())
    }
}

/// The frame Lens froze, inside the viewfinder: press text to select it, pinch to look closer, swipe down to go back to live.
struct LensStill: View {
    let photo: LensPhoto
    let open: (WebPage) -> Void
    let close: () -> Void
    @State private var drag: CGFloat = 0

    var body: some View {
        ZStack {
            Color.black
            ZoomableImage(image: photo.image, liveText: true, bottomInset: 64, onTap: {},
                          onDrag: { drag = $0.height },
                          onRelease: { distance, speed in
                              if distance > 90 || speed > 900 { close() } else { withAnimation(.snappy(duration: 0.3)) { drag = 0 } }
                          })
                .offset(y: drag)
                .accessibilityLabel("Frozen picture")
                .accessibilityAction(.escape, close)
            LensResultsBar(image: photo.image, open: open)
                .frame(maxHeight: .infinity, alignment: .bottom).padding(.bottom, 14)
            HStack(spacing: 12) {
                ShareLink(item: Image(uiImage: photo.image), preview: SharePreview("Photo", image: Image(uiImage: photo.image))) { RoundIcon("square.and.arrow.up") }
                    .accessibilityLabel("Share")
                Button(action: close) { RoundIcon("xmark") }.accessibilityLabel("Back to live view")
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topTrailing).padding(12)
        }
    }
}

struct RoundIcon: View {
    let name: String
    let tint: Color
    init(_ name: String, tint: Color = .white) { self.name = name; self.tint = tint }
    var body: some View {
        Image(systemName: name).font(.headline).foregroundStyle(tint).frame(width: 44, height: 44).background(.ultraThinMaterial, in: Circle())
    }
}
