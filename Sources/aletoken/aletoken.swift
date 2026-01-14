import Foundation

public final class AleToken: @unchecked Sendable {
    
    /// cl100k_base pattern - used by GPT-4, GPT-3.5-turbo, text-embedding-ada-002
    private static let cl100kPattern = #"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"#
    
    /// o200k_base pattern - used by GPT-4o, GPT-4o-mini
    private static let o200kPattern = #"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"#
    
    public enum Encoding: String, Sendable, CaseIterable, Codable {
        case cl100k_base
        case o200k_base
        
        var pattern: String {
            switch self {
            case .cl100k_base: return AleToken.cl100kPattern
            case .o200k_base: return AleToken.o200kPattern
            }
        }
        
        public var baseVocabularySize: Int {
            switch self {
            case .cl100k_base: return 100256
            case .o200k_base: return 199998
            }
        }
    }
    
    // Raw memory buffer that holds all vocabulary bytes contiguously.
    // We use manual allocation to guarantee pointer stability for dictionary keys.
    private let vocabBuffer: UnsafeMutableBufferPointer<UInt8>
    
    // Fast lookup table using pointer-based views
    private let rankMap: [BytesView: Int]
    
    private let reverseRanks: [Int: [UInt8]]
    private let specialTokens: [String: Int]
    private let reverseSpecialTokens: [Int: String]
    private let tokenPatternRegex: Regex<AnyRegexOutput>
    private let specialTokenRegex: Regex<AnyRegexOutput>?
    
    public let encoding: Encoding
    public var vocabularySize: Int { rankMap.count }
    public var totalVocabularySize: Int { rankMap.count + specialTokens.count }
    
    deinit {
        // Clean up manual memory
        vocabBuffer.deallocate()
    }
    
    public init(
        ranks: [[UInt8]: Int],
        specialTokens: [String: Int] = [:],
        encoding: Encoding = .cl100k_base
    ) throws {
        self.encoding = encoding
        self.specialTokens = specialTokens

        var reverse: [Int: [UInt8]] = [:]
        reverse.reserveCapacity(ranks.count)
        
        let totalBytes = ranks.keys.reduce(0) { $0 + $1.count }
        
        // Allocate stable memory manually
        let buffer = UnsafeMutableBufferPointer<UInt8>.allocate(capacity: totalBytes)
        
        let sortedRanks = ranks.sorted { $0.value < $1.value }
        var map: [BytesView: Int] = [:]
        map.reserveCapacity(ranks.count)
        
        var currentOffset = 0
        guard let baseAddress = buffer.baseAddress else {
            throw AleTokenError.incompleteVocabulary(missingBytes: []) // Should not happen on alloc success
        }
        
        for (bytes, rank) in sortedRanks {
            // Copy bytes to stable buffer
            let count = bytes.count
            // Unsafe copy is faster
            bytes.withUnsafeBufferPointer { srcBuffer in
                if let src = srcBuffer.baseAddress {
                    baseAddress.advanced(by: currentOffset).initialize(from: src, count: count)
                }
            }
            
            // Create View into stable buffer
            let view = BytesView(start: baseAddress.advanced(by: currentOffset), count: count)
            map[view] = rank
            
            // Update standard reverse map
            reverse[rank] = bytes
            
            currentOffset += count
        }
  
        self.vocabBuffer = buffer
        self.rankMap = map
        self.reverseRanks = reverse
        
        var reverseSpecial: [Int: String] = [:]
        reverseSpecial.reserveCapacity(specialTokens.count)
        for (str, id) in specialTokens {
            reverseSpecial[id] = str
        }
        self.reverseSpecialTokens = reverseSpecial

        do {
            self.tokenPatternRegex = try Regex(encoding.pattern)
            
            if !specialTokens.isEmpty {
                let escapedSpecials = specialTokens.keys
                    .sorted { $0.count > $1.count }
                    .map { NSRegularExpression.escapedPattern(for: $0) }
                let specialPattern = "(" + escapedSpecials.joined(separator: "|") + ")"
                self.specialTokenRegex = try Regex(specialPattern)
            } else {
                self.specialTokenRegex = nil
            }
        } catch {
            buffer.deallocate()
            throw AleTokenError.regexCompilationFailed("Pattern: \(error.localizedDescription)")
        }
    }
    
    public convenience init(
        ranks: [Data: Int],
        specialTokens: [String: Int] = [:],
        encoding: Encoding = .cl100k_base
    ) throws {
        let byteRanks = Dictionary(uniqueKeysWithValues: ranks.map { (Array($0.key), $0.value) })
        try self.init(ranks: byteRanks, specialTokens: specialTokens, encoding: encoding)
    }
    
    // MARK: - Encoding
    
    public func encode(
        _ text: String,
        allowedSpecial: Set<String> = []
    ) -> [Int] {
        guard !text.isEmpty else { return [] }
        
        guard let specialRegex = specialTokenRegex else {
            return encodeOrdinary(text)
        }
        
        var tokens: [Int] = []
        tokens.reserveCapacity(text.utf8.count / 4)
        
        var currentIndex = text.startIndex
        
        for match in text.matches(of: specialRegex) {
            let matchRange = match.range
            
            if matchRange.lowerBound > currentIndex {
                let segment = String(text[currentIndex..<matchRange.lowerBound])
                tokens.append(contentsOf: encodeOrdinary(segment))
            }
            
            let matchedString = String(text[matchRange])
            if allowedSpecial.contains(matchedString), let id = specialTokens[matchedString] {
                tokens.append(id)
            } else {
                tokens.append(contentsOf: encodeOrdinary(matchedString))
            }
            currentIndex = matchRange.upperBound
        }
        
        if currentIndex < text.endIndex {
            let segment = String(text[currentIndex...])
            tokens.append(contentsOf: encodeOrdinary(segment))
        }
        
        return tokens
    }
    
    public func encodeWithAllSpecial(_ text: String) -> [Int] {
        return encode(text, allowedSpecial: Set(specialTokens.keys))
    }
    
    public func encodeOrdinary(_ text: String) -> [Int] {
        guard !text.isEmpty else { return [] }
        var tokens: [Int] = []
        tokens.reserveCapacity(text.utf8.count / 4)
        
        for match in text.matches(of: tokenPatternRegex) {
            let chunk = text[match.range]
            let chunkBytes = Array(chunk.utf8) // Allocation unavoidable due to Regex API
            
            // Pass buffer pointer to optimized encoder
            chunkBytes.withUnsafeBufferPointer { buffer in
                if let base = buffer.baseAddress {
                    let result = bytePairEncode(start: base, count: buffer.count)
                    tokens.append(contentsOf: result)
                }
            }
        }
        return tokens
    }
    
    /// Optimized BPE utilizing Unsafe Pointers and Zero-Allocation lookups
    private func bytePairEncode(start: UnsafePointer<UInt8>, count: Int) -> [Int] {
        // Fast path: Single Byte
        if count == 1 {
            let view = BytesView(start: start, count: 1)
            if let rank = rankMap[view] { return [rank] }
            assertionFailure("AleToken: Byte not found in vocabulary")
            return []
        }
        
        // Fast path: Whole chunk is a known token
        let fullView = BytesView(start: start, count: count)
        if let rank = rankMap[fullView] { return [rank] }
        
        // BPE Merge Logic
        // Uses index-based linked list to avoid array reshuffling
        struct Node {
            var start: Int    // Offset from 'start' pointer
            var length: Int
            var rank: Int
            var prev: Int
            var next: Int
        }
        
        var nodes: [Node] = []
        nodes.reserveCapacity(count)
        for i in 0..<count {
            nodes.append(Node(start: i, length: 1, rank: Int.max, prev: i - 1, next: i + 1))
        }
        nodes[count - 1].next = -1
        
        // Helper: Check rank of a pair without allocating memory
        // Uses 'BytesView' to hash bytes directly from the source pointer
        func getRank(_ idx: Int) -> Int {
            let nextIdx = nodes[idx].next
            if nextIdx == -1 { return Int.max }
            
            let length = nodes[idx].length + nodes[nextIdx].length
            let offset = nodes[idx].start
            
            let view = BytesView(start: start.advanced(by: offset), count: length)
            return rankMap[view] ?? Int.max
        }
        
        // Initial rank calculation
        for i in 0..<count - 1 {
            nodes[i].rank = getRank(i)
        }
        
        var nodeCount = count
        
        // Merge Loop
        while nodeCount > 1 {
            var minRank = Int.max
            var bestIdx = -1
            
            // Find minimum rank (Potential SIMD target, but linear scan is fast for small chunks)
            var curr = 0
            while curr != -1 {
                if nodes[curr].rank < minRank {
                    minRank = nodes[curr].rank
                    bestIdx = curr
                }
                curr = nodes[curr].next
            }
            
            if minRank == Int.max { break }
            
            // Perform Merge
            let nextIdx = nodes[bestIdx].next
            nodes[bestIdx].length += nodes[nextIdx].length
            nodes[bestIdx].next = nodes[nextIdx].next
            nodes[bestIdx].rank = Int.max // invalidate
            
            if nodes[bestIdx].next != -1 {
                nodes[nodes[bestIdx].next].prev = bestIdx
            }
            
            // Recalculate ranks
            nodes[bestIdx].rank = getRank(bestIdx)
            if nodes[bestIdx].prev != -1 {
                nodes[nodes[bestIdx].prev].rank = getRank(nodes[bestIdx].prev)
            }
            
            nodeCount -= 1
        }
        
        // Collect Result
        var result: [Int] = []
        result.reserveCapacity(nodeCount)
        
        var ptr = 0
        while ptr != -1 {
            let node = nodes[ptr]
            let view = BytesView(start: start.advanced(by: node.start), count: node.length)
            
            if let token = rankMap[view] {
                result.append(token)
            } else {
                // Fallback: This only happens if vocabulary is incomplete
                for i in 0..<node.length {
                    let bView = BytesView(start: start.advanced(by: node.start + i), count: 1)
                    if let t = rankMap[bView] { result.append(t) }
                }
            }
            ptr = nodes[ptr].next
        }
        
        return result
    }
    
    public func decode(_ tokens: [Int]) -> String {
        guard !tokens.isEmpty else { return "" }
        
        var allBytes = Data()
        allBytes.reserveCapacity(tokens.count * 4)
        
        for token in tokens {
            if let bytes = reverseRanks[token] {
                allBytes.append(contentsOf: bytes)
            } else if let special = reverseSpecialTokens[token] {
                allBytes.append(contentsOf: special.utf8)
            }
        }
        
        return String(decoding: allBytes, as: UTF8.self)
    }
    
    public func decodeToken(_ token: Int) -> String? {
        if let bytes = reverseRanks[token] {
            return String(decoding: bytes, as: UTF8.self)
        } else if let special = reverseSpecialTokens[token] {
            return special
        }
        return nil
    }
    
    public func decodeTokenBytes(_ token: Int) -> [UInt8]? {
        if let bytes = reverseRanks[token] {
            return bytes
        } else if let special = reverseSpecialTokens[token] {
            return Array(special.utf8)
        }
        return nil
    }
    
    public func countTokens(_ text: String, allowedSpecial: Set<String> = []) -> Int {
        return encode(text, allowedSpecial: allowedSpecial).count
    }
    
    public func countChatTokens(
        messages: [(role: String, content: String)],
        model: String = "gpt-4"
    ) -> Int {
        let (tokensPerMessage, _) = chatOverhead(for: model)
        var numTokens = 0
        for message in messages {
            numTokens += tokensPerMessage
            numTokens += countTokens(message.role)
            numTokens += countTokens(message.content)
        }
        numTokens += 3
        return numTokens
    }
    
    public func countChatTokens(
        messages: [(role: String, content: String, name: String?)],
        model: String = "gpt-4"
    ) -> Int {
        let (tokensPerMessage, tokensPerName) = chatOverhead(for: model)
        var numTokens = 0
        for message in messages {
            numTokens += tokensPerMessage
            numTokens += countTokens(message.role)
            numTokens += countTokens(message.content)
            if let name = message.name {
                numTokens += countTokens(name)
                numTokens += tokensPerName
            }
        }
        numTokens += 3
        return numTokens
    }
    
    private func chatOverhead(for model: String) -> (Int, Int) {
        let modelLower = model.lowercased()
        if modelLower.contains("gpt-4o") { return (4, -1) }
        else if modelLower.contains("gpt-4") { return (3, 1) }
        else if modelLower.contains("gpt-3.5-turbo") { return (4, -1) }
        else { return (3, 1) }
    }
    
    public func validateVocabulary() -> [UInt8] {
        var missing: [UInt8] = []
        for byte: UInt8 in 0...255 {
            let exists = reverseRanks.values.contains { $0.count == 1 && $0[0] == byte }
            if !exists { missing.append(byte) }
        }
        return missing
    }
    
    public func canEncodeAnyText() -> Bool {
        return validateVocabulary().isEmpty
    }
    
    public func truncate(_ text: String, maxTokens: Int, allowedSpecial: Set<String> = []) -> String {
        let tokens = encode(text, allowedSpecial: allowedSpecial)
        if tokens.count <= maxTokens { return text }
        return decode(Array(tokens.prefix(maxTokens)))
    }
    
    public func chunk(_ text: String, maxTokensPerChunk: Int, allowedSpecial: Set<String> = []) -> [String] {
        let tokens = encode(text, allowedSpecial: allowedSpecial)
        if tokens.count <= maxTokensPerChunk { return [text] }
        var chunks: [String] = []
        var start = 0
        while start < tokens.count {
            let end = min(start + maxTokensPerChunk, tokens.count)
            chunks.append(decode(Array(tokens[start..<end])))
            start = end
        }
        return chunks
    }
    
    public func verifyRegexMatches(_ text: String) -> [String] {
        var matches: [String] = []
        for match in text.matches(of: tokenPatternRegex) {
            matches.append(String(text[match.range]))
        }
        return matches
    }
}

// MARK: - File Loading

extension AleToken {
    public static func load(
        fromFile url: URL,
        specialTokens: [String: Int]? = nil,
        encoding: Encoding? = nil,
        validateVocabulary: Bool = true
    ) throws -> AleToken {
        guard FileManager.default.fileExists(atPath: url.path) else {
            throw AleTokenError.fileNotFound(url)
        }
        
        let content: String
        do { content = try String(contentsOf: url, encoding: .utf8) }
        catch { throw AleTokenError.fileReadFailed(error.localizedDescription) }
        
        var ranks: [[UInt8]: Int] = [:]
        ranks.reserveCapacity(100_000)
        
        content.enumerateLines { line, _ in
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            guard !trimmed.isEmpty, let spaceIndex = trimmed.firstIndex(of: " ") else { return }
            
            let base64Part = String(trimmed[..<spaceIndex])
            let rankPart = String(trimmed[trimmed.index(after: spaceIndex)...])
            
            if let data = Data(base64Encoded: base64Part), let rank = Int(rankPart) {
                ranks[Array(data)] = rank
            }
        }
        
        if ranks.isEmpty { throw AleTokenError.invalidFileFormat("No valid ranks found") }
        
        let detectedEncoding = encoding ?? detectEncoding(from: url)
        let special = specialTokens ?? defaultSpecialTokens(for: detectedEncoding)
        let tokenizer = try AleToken(ranks: ranks, specialTokens: special, encoding: detectedEncoding)
        
        if validateVocabulary {
            let missing = tokenizer.validateVocabulary()
            if !missing.isEmpty { throw AleTokenError.incompleteVocabulary(missingBytes: missing) }
        }
        return tokenizer
    }
    
    public static func load(
        fromBundle bundle: Bundle = .main,
        resourceName: String = "cl100k_base",
        extension ext: String = "tiktoken",
        specialTokens: [String: Int]? = nil,
        encoding: Encoding? = nil,
        validateVocabulary: Bool = true
    ) throws -> AleToken {
        guard let url = bundle.url(forResource: resourceName, withExtension: ext) else {
            throw AleTokenError.fileNotFound(URL(fileURLWithPath: "\(resourceName).\(ext)"))
        }
        return try load(fromFile: url, specialTokens: specialTokens, encoding: encoding, validateVocabulary: validateVocabulary)
    }
    
    private static func detectEncoding(from url: URL) -> Encoding {
        url.lastPathComponent.lowercased().contains("o200k") ? .o200k_base : .cl100k_base
    }
    
    private static func defaultSpecialTokens(for encoding: Encoding) -> [String: Int] {
        switch encoding {
        case .cl100k_base: return cl100kSpecialTokens
        case .o200k_base: return o200kSpecialTokens
        }
    }
    
    public static let cl100kBaseSpecialTokens: [String: Int] = [
        "<|endoftext|>": 100257, "<|fim_prefix|>": 100258, "<|fim_middle|>": 100259,
        "<|fim_suffix|>": 100260, "<|endofprompt|>": 100276
    ]
    
    public static let cl100kSpecialTokens: [String: Int] = [
        "<|endoftext|>": 100257, "<|fim_prefix|>": 100258, "<|fim_middle|>": 100259,
        "<|fim_suffix|>": 100260, "<|im_start|>": 100264, "<|im_end|>": 100265,
        "<|endofprompt|>": 100276
    ]
    
    public static let o200kSpecialTokens: [String: Int] = [
        "<|endoftext|>": 199999, "<|endofprompt|>": 200018, "<|im_start|>": 200264, "<|im_end|>": 200265
    ]
}

/// A lightweight, non-owning view into a byte buffer.
/// Acts as a dictionary key without copying memory.
fileprivate struct BytesView: Hashable, @unchecked Sendable {
    let start: UnsafePointer<UInt8>
    let count: Int
    
    func hash(into hasher: inout Hasher) {
        let buffer = UnsafeBufferPointer(start: start, count: count)
        hasher.combine(bytes: UnsafeRawBufferPointer(buffer))
    }
    
    static func == (lhs: BytesView, rhs: BytesView) -> Bool {
        if lhs.count != rhs.count { return false }
        return memcmp(lhs.start, rhs.start, lhs.count) == 0
    }
}

// MARK: - Errors

public enum AleTokenError: Error, LocalizedError, Sendable {
    case fileNotFound(URL), fileReadFailed(String), invalidFileFormat(String)
    case regexCompilationFailed(String), incompleteVocabulary(missingBytes: [UInt8])
    case unknownToken(Int), encodingMismatch(expected: String, actual: String)
    
    public var errorDescription: String? {
        switch self {
        case .fileNotFound(let url): return "Aletoken file not found at: \(url.path)"
        case .fileReadFailed(let msg): return "Failed to read file: \(msg)"
        case .invalidFileFormat(let msg): return "Invalid tiktoken format: \(msg)"
        case .regexCompilationFailed(let msg): return "Regex compilation failed: \(msg)"
        case .incompleteVocabulary(let bytes): return "Vocabulary missing \(bytes.count) byte(s)"
        case .unknownToken(let t): return "Unknown token ID: \(t)"
        case .encodingMismatch(let e, let a): return "Encoding mismatch: expected \(e), got \(a)"
        }
    }
}
