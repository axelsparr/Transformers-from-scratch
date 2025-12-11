attention is all you need paper 2017 uses encoder-decoder for translation

one of their first insights is to reduce the number of operations to relate two elements in the sequence to a constant term. previously all network were convolutional which made the num of ops linear or logarithmic (sublinear)
- ConvS2S uses fixed kernel size (sliding window size) => linear
- ByteNet uses dilation ie it skips every d-1 input positions 
    - normal     x1 x2 x3
    - dilation=2 x1 _  x3 _ x5
- specifically ByteNet increases the dilation exponentially every layer 1,2,4,8 etc
- kernel size directly determines how many neighbours a token can influence in each layer. That means the kernel size is fixed at 3 each x can only influence one to the left and one to the right ie x1 x2 x3. Therefore in order for x1 to influence x5 we need 4 layers of 3 width fields because each time one more element can get influenced
- If we instead increase the dilation exponentially this shrinks to a logarithmic length required, every layer increases how many neighbours can be influenced by a factor of 2.
- In summary conv nets, with or without dilation need to scale depth in order to create influences between tokens, ie depth needs to increase linearly/logarithmically as sequence length increases.
    - This biases the model to local features (Why?)
    - Long range dependencies become harder to learn because the gradients must propogate through L layers
    - This inherently reduces parallelism as sequence length increases, as the model becomes deeper and deeper. And depth wise parallelism isnt possible.
    - Each time the representation becomes compressed in to a fixed size vector (similar to RNNs) which:
        - dilutes long range dependencies
        - blurrs representations
        - again causes local features to dominate


Transformers architecture
- Inputs are mapped to tokens
- Tokens are embedded
- Positional encoding is added to the embedding
- 6 encoder blocks
    - 