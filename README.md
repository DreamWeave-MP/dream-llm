# dream-llm

Language models on the GPU for Jess, over `@jess/tensor`: reads a GGUF file's header and tokenizer,
puts its tensors on the GPU as they are in the file, and decodes text a token at a time without
stopping a frame.

```luau
--!strict
local llm = require '@dream-llm'
local tensor = require '@jess/tensor'

local engine = tensor.engine(jess.gpu.device { power = 'high' })
local opened = assert(llm.open 'model.gguf')
local loaded = assert(llm.load(engine, opened, { capacity = 2048 }))
loaded.loading:wait()

local session = assert(loaded.session())
local words = opened.tokenizer
local generation = assert(session:generate {
  ids = words:encode 'The capital of France is',
  most = 32,
  token = function(id) print(words:piece(id)) end,
})

while generation:poll() do
end
```

An application calls `poll` once a frame, and never `wait`.

## What it reads

| | |
|---|---|
| Files | GGUF 2 and 3; safetensors headers |
| Tensors | f32, f16, q8_0, q4_0, q4_K, q6_K |
| Architectures | `llama`, `smollm3`, without scaled rotary positions or biases |
| Tokenizers | `gpt2` with the `llama-bpe`, `llama3`, `llama-v3`, or `smaug-bpe` splits |

Anything else is refused by name when the file is opened; a tensor that is missing or of another shape,
when a session is made. `llm.open` reads GGUF, since a safetensors
file carries no tokenizer; `llm.read` reads either's tensors.

## Bounds

A file may be anything. Every count, length, and offset is checked against the file's size first,
and a file asking for more than this is refused:

| | GGUF | safetensors |
|---|---|---|
| Header | 64 MiB | 16 MiB |
| Tensors | 65536 | 65536 |
| Dimensions of one | 4 | 4 |
| Metadata keys | 65536 | |
| Elements of all arrays | 4194304 | |
| Arrays inside arrays | 4 | 8 levels of JSON |
| Bytes of a metadata key, and of a tensor's name | 65535, 1024 | |

Tensors that share bytes are refused, so a file never takes more memory than it is long. A tokenizer
with more tokens than the model has rows for is refused too.
A sparse file takes no room on disk for what it says it holds, so `llm.load` loads only the tensors
the model reads, and refuses them before anything is made on the GPU if they take more than
`memory` (8 GiB by default).

## Decoding

- The GPU finds the likeliest tokens, 64 by default and at most 512, and only they are read back. Temperature, top-k,
  top-p, and the repetition penalty work on those.
- A prompt on a device with matrices of its own keeps the sums of its largest multiplies as halves,
  which is faster and a little rounder: `halfSums = false` in `llm.load`'s options keeps floats.
- Attention keeps its keys and values as halves where the device unpacks them, which halves the
  cache's memory and what each step reads of it: `halfCache = false` keeps floats.
- A seed gives the same text on the same device.
- `cancel` ends a generation at once. A run on its way finishes, and what it read stays in the cache:
  `session.held` is exactly the ids the cache holds, and `session:keep(count)` forgets the rest.
- A full cache ends a generation with `full`. Ids that don't fit are refused before anything runs.
- A run that can't start, or that scores a token as no number, ends a generation with `failed`, and
  `poll` throws why. A sum past 65504 does that with half sums, so `halfSums = false` is the fix
  for a model whose sums run that large.
- A session goes with its runtime. An application that restarts makes another and gives it the ids
  again, if it kept them.
