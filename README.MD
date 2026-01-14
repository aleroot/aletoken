# AleToken

AleToken is a single file Swift package to perform high-performance BPE (Byte Pair Encoding) tokenization.

Some key features include:

- **High Performance**: Optimized algorithm using direct pointer arithmetic for zero-copy lookups.
- **Model Support**: Full support for `cl100k_base` (GPT-4, GPT-3.5) and `o200k_base` (GPT-4o).
- **Zero Dependencies**: Pure Swift implementation with no external C/C++ dependencies.
- **Utilities**: Built-in helpers for token counting, truncation, and chat message estimation.

# Using AleToken

AleToken is available as a Swift Package. However *AleToken is a simple single file library so in the case you find it easier you can simply download the file and import it into your project.*

Add the following dependency to your Package.swift:

```swift
.package(url: "[https://github.com/aleroot/aletoken](https://github.com/aleroot/aletoken)", branch: "main"),

```

Then add the library to the target as a dependency:

```swift
.target(
    name: "YourTargetName",
    dependencies: [
        .product(name: "aletoken", package: "aletoken")
    ]),

```

Alternatively, add `https://github.com/aleroot/aletoken` to the `Project Dependencies` and set the `Dependency Rule` to `Branch` and `main` in Xcode.

# Quick Start

You can get started by loading a standard vocabulary file (like `cl100k_base.tiktoken`).

```swift
import aletoken

let url = Bundle.module.url(forResource: "cl100k_base", withExtension: "tiktoken")!
let tokenizer = try AleToken.load(fromFile: url, encoding: .cl100k_base)

let text = "Hello, world!"
let tokens = tokenizer.encode(text)

let decoded = tokenizer.decode(tokens)
print(decoded) // "Hello, world!"

```

# Documentation

The package includes several advanced utilities for working with LLM contexts.

### Token Counting

Essential for estimating API usage costs or context window limits.

```swift
let count = tokenizer.countTokens("This is a test sentence.")

```

### Chat Completion Estimates

Calculate the exact token count for chat messages, accounting for model-specific overhead (e.g., GPT-4 vs GPT-3.5).

```swift
let messages = [
    (role: "system", content: "You are a helpful assistant."),
    (role: "user", content: "Explain quantum computing.")
]

// Returns the exact token count including message formatting overhead
let total = tokenizer.countChatTokens(messages: messages, model: "gpt-4")

```

### Special Tokens

Handle special tokens safely. By default, they are treated as text.

```swift
// Safe: Encoded as text characters
let safe = tokenizer.encode("<|endoftext|>") 

// Allowed: Encoded as the special token ID
let special = tokenizer.encode("<|endoftext|>", allowedSpecial: ["<|endoftext|>"])

```
