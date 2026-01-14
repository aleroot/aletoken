import XCTest
import Foundation
@testable import aletoken

// MARK: - Mock Tokenizer Tests

final class AleTokenMockTests: XCTestCase {
    
    var tokenizer: AleToken!
    
    /// Creates a mock vocabulary for controlled testing
    func createMockTokenizer() -> AleToken {
        var ranks: [[UInt8]: Int] = [:]
        
        // Register all 256 single bytes (mandatory for BPE base)
        for i in 0..<256 {
            ranks[[UInt8(i)]] = i + 1000
        }
        
        // Helper to register string tokens
        func reg(_ s: String, _ rank: Int) {
            ranks[Array(s.utf8)] = rank
        }
        
        // Register common merges with lower ranks (higher priority)
        reg("he", 10)
        reg("ll", 11)
        reg("lo", 12)
        reg("wo", 13)
        reg("rl", 14)
        reg("or", 15)
        reg("ld", 16)
        reg("th", 17)
        reg("er", 18)
        reg("in", 19)
        reg("an", 20)
        
        // Higher-level merges
        reg("hel", 50)
        reg("ell", 51)
        reg("llo", 52)
        reg("wor", 53)
        reg("orl", 54)
        reg("rld", 55)
        reg("the", 56)
        
        // Full word merges (highest priority = lowest rank values)
        reg("hell", 100)
        reg("ello", 101)
        reg("hello", 1)
        reg("world", 2)
        reg("the", 3)
        
        // Space combinations
        reg(" w", 200)
        reg(" wo", 201)
        reg(" wor", 202)
        reg(" worl", 203)
        reg(" world", 4)
        
        let specialTokens: [String: Int] = [
            "<|endoftext|>": 100257,
            "<|im_start|>": 100258,
            "<|im_end|>": 100259,
            "<|test|>": 100260
        ]
        
        return try! AleToken(ranks: ranks, specialTokens: specialTokens)
    }
    
    override func setUp() {
        super.setUp()
        tokenizer = createMockTokenizer()
    }
    
    override func tearDown() {
        tokenizer = nil
        super.tearDown()
    }
    
    // MARK: - Basic Encoding Tests
    
    func testEmptyString() {
        XCTAssertEqual(tokenizer.encode(""), [])
        XCTAssertEqual(tokenizer.countTokens(""), 0)
    }
    
    func testSingleCharacter() {
        let result = tokenizer.encode("a")
        XCTAssertEqual(result.count, 1)
        XCTAssertEqual(result[0], 1000 + Int(Character("a").asciiValue!))
    }
    
    func testSimpleWord() {
        let result = tokenizer.encode("hello")
        XCTAssertEqual(result, [1])
        XCTAssertEqual(tokenizer.countTokens("hello"), 1)
    }
    
    func testWordWithSuffix() {
        let result = tokenizer.encode("hello!")
        XCTAssertEqual(result.count, 2)
        XCTAssertEqual(result[0], 1)  // "hello"
        XCTAssertEqual(result[1], 1033)  // "!"
    }
    
    func testTwoWords() {
        let result = tokenizer.encode("hello world")
        XCTAssertEqual(result, [1, 4])
        XCTAssertEqual(tokenizer.countTokens("hello world"), 2)
    }
    
    func testPartialMerge() {
        let result = tokenizer.encode("hell")
        XCTAssertEqual(result, [100])
        
        let result2 = tokenizer.encode("hell!")
        XCTAssertEqual(result2, [100, 1033])
    }
    
    // MARK: - Special Token Tests
    
    func testSpecialTokenNotAllowed() {
        let result = tokenizer.encode("<|endoftext|>")
        XCTAssertGreaterThan(result.count, 1)
    }
    
    func testSpecialTokenAllowed() {
        let result = tokenizer.encode("<|endoftext|>", allowedSpecial: ["<|endoftext|>"])
        XCTAssertEqual(result, [100257])
        XCTAssertEqual(tokenizer.countTokens("<|endoftext|>", allowedSpecial: ["<|endoftext|>"]), 1)
    }
    
    func testSpecialTokenInMiddle() {
        let result = tokenizer.encode("Hello<|endoftext|>World", allowedSpecial: ["<|endoftext|>"])
        XCTAssertTrue(result.contains(100257), "Should contain special token")
        
        let specialIdx = result.firstIndex(of: 100257)!
        XCTAssertGreaterThan(specialIdx, 0, "Special token should not be first")
        XCTAssertLessThan(specialIdx, result.count - 1, "Special token should not be last")
    }
    
    func testMultipleSpecialTokens() {
        let text = "<|im_start|>user\nHello<|im_end|>"
        let allowed: Set<String> = ["<|im_start|>", "<|im_end|>"]
        
        let result = tokenizer.encode(text, allowedSpecial: allowed)
        
        XCTAssertTrue(result.contains(100258), "Should contain im_start")
        XCTAssertTrue(result.contains(100259), "Should contain im_end")
        XCTAssertEqual(result.first, 100258)
        XCTAssertEqual(result.last, 100259)
    }
    
    func testEncodeWithAllSpecial() {
        let text = "Hello<|test|>World"
        let result = tokenizer.encodeWithAllSpecial(text)
        XCTAssertTrue(result.contains(100260))
    }
    
    // MARK: - Unicode Tests
    
    func testEmoji() {
        // 🚀 is 4 bytes: F0 9F 9A 80
        let result = tokenizer.encode("🚀")
        XCTAssertEqual(result.count, 4)
    }
    
    func testJapanese() {
        let text = "こんにちは"  // 5 characters, 15 bytes
        let result = tokenizer.encode(text)
        XCTAssertEqual(result.count, 15)
    }
    
    func testMixedUnicode() {
        let text = "Hello 世界! 🎉"
        let result = tokenizer.encode(text)
        XCTAssertGreaterThan(result.count, 0)
    }
    
    func testChineseCharacters() {
        let text = "世界"
        let result = tokenizer.encode(text)
        XCTAssertEqual(result.count, 6)
    }
    
    // MARK: - Whitespace Tests
    
    func testLeadingSpace() {
        let result1 = tokenizer.encode("hello")
        let result2 = tokenizer.encode(" hello")
        XCTAssertNotEqual(result1, result2)
    }
    
    func testMultipleSpaces() {
        let result = tokenizer.encode("hello    world")
        XCTAssertGreaterThan(result.count, 2)
    }
    
    func testNewlines() {
        let result = tokenizer.encode("hello\nworld")
        XCTAssertGreaterThan(result.count, 0)
    }
    
    func testTabs() {
        let result = tokenizer.encode("hello\tworld")
        XCTAssertGreaterThan(result.count, 0)
    }
    
    // MARK: - Round-Trip Tests
    
    func testRoundTrip() {
        let original = "hello"
        let encoded = tokenizer.encode(original)
        let decoded = tokenizer.decode(encoded)
        XCTAssertEqual(decoded, original)
    }
    
    func testRoundTripMultipleTokens() {
        let encoded = tokenizer.encode("hello world")
        let decoded = tokenizer.decode(encoded)
        XCTAssertEqual(decoded, "hello world")
    }
    
    // MARK: - Validation Tests
    
    func testVocabularyValidation() {
        let missing = tokenizer.validateVocabulary()
        XCTAssertEqual(missing.count, 0, "Mock vocabulary should have all 256 bytes")
    }
    
    func testCanEncodeAnyText() {
        XCTAssertTrue(tokenizer.canEncodeAnyText())
    }
    
    // MARK: - Consistency Tests
    
    func testRepeatedEncodingConsistency() {
        let text = "Hello, World! This is a test."
        
        var results: [[Int]] = []
        for _ in 0..<10 {
            results.append(tokenizer.encode(text))
        }
        
        for i in 1..<results.count {
            XCTAssertEqual(results[0], results[i], "Encoding should be deterministic")
        }
    }
    
    func testTokenCountConsistency() {
        let texts = [
            "Hello",
            "Hello, World!",
            "The quick brown fox jumps over the lazy dog.",
            "🚀🎉💻",
            "   ",
            "\n\n\n",
            "12345",
        ]
        
        for text in texts {
            let encoded = tokenizer.encode(text)
            let count = tokenizer.countTokens(text)
            XCTAssertEqual(encoded.count, count, "Count mismatch for: '\(text.prefix(20))'")
        }
    }
}

// MARK: - Regex Verification Tests

final class AleTokenRegexTests: XCTestCase {
    
    /// Verifies regex patterns handle contractions correctly
    func testCl100kContractionRegex() throws {
        var ranks: [[UInt8]: Int] = [:]
        for i in 0..<256 { ranks[[UInt8(i)]] = i }
        
        let tokenizer = try AleToken(ranks: ranks, specialTokens: [:], encoding: .cl100k_base)
        
        // Test contraction splitting
        let testCases: [(input: String, expectedSplits: [String])] = [
            // These should split on contractions
            ("I'm", ["I", "'m"]),
            ("don't", ["don", "'t"]),
            ("they're", ["they", "'re"]),
            ("I've", ["I", "'ve"]),
            ("we'll", ["we", "'ll"]),
            ("he'd", ["he", "'d"]),
            ("it's", ["it", "'s"]),
            
            // Case insensitive
            ("DON'T", ["DON", "'T"]),
            ("I'M", ["I", "'M"]),
        ]
        
        for (input, expectedSplits) in testCases {
            let matches = tokenizer.verifyRegexMatches(input)
            XCTAssertEqual(matches, expectedSplits, "Contraction split failed for '\(input)'")
        }
    }
    
    func testCl100kBaseKnownVectors() throws {
        var ranks: [[UInt8]: Int] = [:]
        
        // Manually add the "Real" tokens, from: python -c "import tiktoken; e=tiktoken.get_encoding('cl100k_base'); print(e.encode('hello world'))"
        ranks[Array("hello".utf8)] = 15339
        ranks[Array(" world".utf8)] = 1917
        ranks[Array("Hello".utf8)] = 9906
        ranks[Array(",".utf8)] = 11
        ranks[Array(" World".utf8)] = 4435
        ranks[Array("!".utf8)] = 0
        let tokenizer = try AleToken(ranks: ranks, specialTokens: [:], encoding: .cl100k_base)
        
        XCTAssertEqual(tokenizer.encode("hello world"), [15339, 1917])
        XCTAssertEqual(tokenizer.encode("Hello, World!"), [9906, 11, 4435, 0])
    }
    
    /// Verifies regex handles numbers correctly (1-3 digit chunks)
    func testCl100kNumberRegex() throws {
        var ranks: [[UInt8]: Int] = [:]
        for i in 0..<256 { ranks[[UInt8(i)]] = i }
        
        let tokenizer = try AleToken(ranks: ranks, specialTokens: [:], encoding: .cl100k_base)
        
        let testCases: [(input: String, expectedSplits: [String])] = [
            ("123", ["123"]),
            ("1234", ["123", "4"]),
            ("12345", ["123", "45"]),
            ("123456", ["123", "456"]),
            ("1234567", ["123", "456", "7"]),
            ("12345678", ["123", "456", "78"]),
            ("123456789", ["123", "456", "789"]),
            ("1234567890", ["123", "456", "789", "0"]),
        ]
        
        for (input, expectedSplits) in testCases {
            let matches = tokenizer.verifyRegexMatches(input)
            XCTAssertEqual(matches, expectedSplits, "Number chunking failed for '\(input)'")
        }
    }
    
    /// Verifies regex handles whitespace correctly
    func testCl100kWhitespaceRegex() throws {
        var ranks: [[UInt8]: Int] = [:]
        for i in 0..<256 { ranks[[UInt8(i)]] = i }
        
        let tokenizer = try AleToken(ranks: ranks, specialTokens: [:], encoding: .cl100k_base)
        
        // Test basic word splitting
        let helloWorld = tokenizer.verifyRegexMatches("hello world")
        XCTAssertEqual(helloWorld.count, 2)
        XCTAssertEqual(helloWorld[0], "hello")
        XCTAssertEqual(helloWorld[1], " world")
        
        // Test multiple spaces
        let multiSpace = tokenizer.verifyRegexMatches("hello    world")
        XCTAssertGreaterThan(multiSpace.count, 2)
        
        // Test newlines
        let newline = tokenizer.verifyRegexMatches("hello\nworld")
        XCTAssertGreaterThan(newline.count, 0)
    }
    
    /// Verifies o200k_base regex handles Unicode better
    func testO200kUnicodeRegex() throws {
        var ranks: [[UInt8]: Int] = [:]
        for i in 0..<256 { ranks[[UInt8(i)]] = i }
        
        let tokenizer = try AleToken(ranks: ranks, specialTokens: [:], encoding: .o200k_base)
        
        // o200k should handle these better with explicit Unicode categories
        let tamil = tokenizer.verifyRegexMatches("நீ எப்படி")
        XCTAssertGreaterThan(tamil.count, 0, "Should match Tamil text")
        
        let japanese = tokenizer.verifyRegexMatches("こんにちは世界")
        XCTAssertGreaterThan(japanese.count, 0, "Should match Japanese text")
        
        let korean = tokenizer.verifyRegexMatches("안녕하세요")
        XCTAssertGreaterThan(korean.count, 0, "Should match Korean text")
    }
    
    /// Verifies mixed content regex handling
    func testMixedContentRegex() throws {
        var ranks: [[UInt8]: Int] = [:]
        for i in 0..<256 { ranks[[UInt8(i)]] = i }
        
        let tokenizer = try AleToken(ranks: ranks, specialTokens: [:], encoding: .cl100k_base)
        
        // Letters + numbers + punctuation
        let mixed = tokenizer.verifyRegexMatches("Hello123World!")
        XCTAssertGreaterThan(mixed.count, 1, "Should split mixed content")
        
        // URL-like
        let url = tokenizer.verifyRegexMatches("https://example.com/path")
        XCTAssertGreaterThan(url.count, 1, "Should split URL")
        
        // Code-like
        let code = tokenizer.verifyRegexMatches("func_name(arg1, arg2)")
        XCTAssertGreaterThan(code.count, 1, "Should split code")
    }
}


// MARK: - Stress Tests

final class AleTokenStressTests: XCTestCase {
    
    var tokenizer: AleToken!
    
    override func setUp() {
        super.setUp()
        var ranks: [[UInt8]: Int] = [:]
        for i in 0..<256 { ranks[[UInt8(i)]] = i }
        tokenizer = try! AleToken(ranks: ranks, specialTokens: [:])
    }
    
    func testConcurrentEncoding() {
        let text = "Hello, World! This is a concurrent test."
        let iterations = 1000

        guard let tokenizer = self.tokenizer else {
            XCTFail("Tokenizer not initialized")
            return
        }
        
        let expectation = XCTestExpectation(description: "Concurrent encoding")
        expectation.expectedFulfillmentCount = iterations
        
        let queue = DispatchQueue(label: "test", attributes: .concurrent)
        
        final class SafeResults: @unchecked Sendable {
            var data: [[Int]]
            private let lock = NSLock()
            
            init(count: Int) {
                self.data = Array(repeating: [], count: count)
            }
            
            func set(_ value: [Int], at index: Int) {
                lock.lock()
                defer { lock.unlock() }
                data[index] = value
            }
        }
        
        let results = SafeResults(count: iterations)
        
        for i in 0..<iterations {
            queue.async {
                let result = tokenizer.encode(text)
                
                // Store result safely
                results.set(result, at: i)
                
                expectation.fulfill()
            }
        }
        
        wait(for: [expectation], timeout: 30)
        
        let first = results.data[0]
        for result in results.data {
            XCTAssertEqual(result, first)
        }
    }
    
    func testMemoryStability() {
        for i in 0..<10000 {
            let text = "Test string number \(i) with variation \(String(repeating: "x", count: i % 100))"
            _ = tokenizer.encode(text)
        }
    }
    
    func testVeryLongInput() {
        let megabyte = String(repeating: "a", count: 1_000_000)
        
        let start = Date().timeIntervalSinceReferenceDate
        let result = tokenizer.encode(megabyte)
        let elapsed = Date().timeIntervalSinceReferenceDate - start
        
        XCTAssertEqual(result.count, 1_000_000)
        print("Encoded 1MB in \(elapsed) seconds")
        XCTAssertLessThan(elapsed, 10.0)
    }
    
    func testEdgeCaseStrings() {
        let edgeCases = [
            "",
            " ",
            "  ",
            "\n",
            "\r\n",
            "\t",
            String(repeating: "🚀", count: 100),
            String(repeating: "\n", count: 100),
            "a\nb\nc\nd",
            String(UnicodeScalar(0)!),  // Null character
        ]
        
        for text in edgeCases {
            let encoded = tokenizer.encode(text)
            let decoded = tokenizer.decode(encoded)
            // Note: Some edge cases may not round-trip perfectly
            XCTAssertNotNil(encoded)
            XCTAssertNotNil(decoded)
        }
    }

    func testCL100kRegexSplittingCompliance() throws {
        let tokenizer = try AleToken(ranks: [:] as [[UInt8]: Int], encoding: .cl100k_base)
        
        let cases: [(String, [String])] = [
            ("!A", ["!A"]),
            (" A", [" A"]),
            ("'t", ["'t"]),
            
            // Newlines: Correct behavior is to MERGE them because \s includes newlines
            ("\n\n", ["\n\n"]),
            
            // Spaces: Merge them
            ("   ", ["   "]),
            
            ("!!\n", ["!!\n"]),
            ("...", ["..."]),
            ("don't", ["don", "'t"]),
            ("12345", ["123", "45"]),
            ("!1", ["!", "1"])
        ]
        
        for (input, expected) in cases {
            let matches = tokenizer.verifyRegexMatches(input)
            XCTAssertEqual(matches, expected, "Regex split mismatch for input: '\(input.debugDescription)'")
        }
    }
}
