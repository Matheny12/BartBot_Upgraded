from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder

print("Initializing an improved Byte-Level BPE brain...")
# 1. Create a blank BPE tokenizer
# ByteLevel doesn't need an unk_token because it covers all bytes!
tokenizer = Tokenizer(BPE())

# 2. Use ByteLevel pre-tokenizer. 
# This treats spaces as special characters (the 'Ġ' you might have seen in GPT-2)
# and ensures we never lose information about where spaces were.
tokenizer.pre_tokenizer = ByteLevel()

# 3. Use ByteLevel decoder to perfectly reconstruct the text
tokenizer.decoder = ByteLevelDecoder()

# 4. Set the rules: 10,000 tokens is still a good size for this model
trainer = BpeTrainer(
    vocab_size=10000, 
    special_tokens=["<|endoftext|>", "[PAD]", "[CLS]", "[SEP]", "[MASK]"]
)

print("Training tokenizer on datasets...")
# Train it on your exact datasets!
tokenizer.train(files=["ultimate_brain.txt", "alpaca_training.txt"], trainer=trainer)

# 5. Save your custom tokenizer
tokenizer.save("my_custom_bpe.json")
print("Success! Improved tokenizer saved as 'my_custom_bpe.json'")
