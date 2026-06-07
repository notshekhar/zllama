// Umbrella header translated by build.zig (b.addTranslateC) into the "llama"
// Zig module. Exposes llama.cpp + the ggml backend/RPC API so zllama can both
// run inference and shard models across machines over the RPC backend.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-rpc.h"
