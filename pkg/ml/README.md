# ml

Pure-Blood tensor, linear algebra, reverse-mode autograd, neural network layers, optimizers, learning-rate schedulers, and evaluation metrics (`namespace ml`).

- **Zero FFI, `caps: []`:** depends only on `std`.
- **Explicit errors:** every shape mismatch, rank mismatch, invalid axis, out-of-bounds index, overflowing dimension product, or invalid tape node fails with `ml.Error`.
- **Dynamic reverse-mode autograd:** record forward operations on `ml.Tape`, then call `tape.backward(loss)` for exact gradients across shared and diamond graphs.

## Quick start

```blood
namespace demo

pub fn xor_demo() -> f64 fails { ml.Error } {
    let rng = ml.Rng.new(42u64)
    let l1 = ml.Linear.new(2u64, 8u64, mut rng)?
    let l2 = ml.Linear.new(8u64, 1u64, mut rng)?
    let x = ml.Tensor.mat2(4u64, 2u64, [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0])?
    let y = ml.Tensor.mat2(4u64, 1u64, [0.0, 1.0, 1.0, 0.0])?
    let opt = ml.Adam.new(0.05)?
    let last_loss = 0.0
    for _ in 0..400 {
        let tape = ml.Tape.new()
        let xv = tape.constant(x)
        let (h_lin, w1, b1) = l1.forward_tape(mut tape, xv)?
        let hv = tape.tanh(h_lin)?
        let (logits, w2, b2) = l2.forward_tape(mut tape, hv)?
        let loss = tape.bce_with_logits_loss(logits, tape.constant(y))?
        last_loss = tape.item(loss)?
        let grads = tape.backward(loss)?
        opt.next_step()
        opt.step_param(0u64, mut l1.weight, grads[w1.id])?
        opt.step_param(1u64, mut l1.bias, grads[b1.id])?
        opt.step_param(2u64, mut l2.weight, grads[w2.id])?
        opt.step_param(3u64, mut l2.bias, grads[b2.id])?
    }
    last_loss
}
```

## Modules

| File | Contents |
|---|---|
| `ml.blood` | `Error`, `Tensor`, checked shape math, deterministic `Rng` (xorshift64* + Box-Muller) |
| `tensor.blood` | Constructors (`zeros`, `ones`, `filled`, `eye`, `arange`, `linspace`, `uniform`, `randn`, `xavier_uniform`, `he_normal`), indexing, `reshape`, `flatten`, `transpose`, `slice_rows`, `concat_rows`, `stack_rows`, `eq_approx` |
| `ops.blood` | Elementwise arithmetic, activations (`relu`, `leaky_relu`, `sigmoid`, `tanh_t`, `silu`, `gelu`), numerically stable `softmax` and `log_softmax`, global and axis reductions, `add_bias_rows` |
| `linalg.blood` | `dot`, `matvec`, `outer`, cache-friendly `i-k-j` `matmul`, `matmul_at_b`, `matmul_a_bt`, `batch_matmul`, `trace`, `cosine_similarity` |
| `autograd.blood` | Dynamic Wengert `Tape`, `Var`, `backward()` across all recorded ops including `mse_loss`, `bce_with_logits_loss`, and `cross_entropy_logits` |
| `nn.blood` | `Activation`, `Linear`, `Embedding`, `LayerNorm`, `BatchNorm1d`, `dropout`, standalone losses (`mse_loss`, `mae_loss`, `huber_loss`, `bce_with_logits_loss`, `cross_entropy_loss`) |
| `vision_attn.blood` | `RmsNorm`, causal `MultiHeadAttention`, `conv1d`, `conv2d`, `max_pool2d`, `avg_pool2d` |
| `transformer.blood` | `SwiGluMlp`, `TransformerBlock`, `TransformerLm`, `sample_greedy`, `sample_temperature`, `generate_greedy` |
| `recurrent.blood` | `RnnCell`, `GruCell`, `LstmCell`, `sinusoidal_positional_encoding`, `rope_apply` |
| `quant.blood` | `quantize_i8_symmetric`, `quantize_u8_affine`, `quantize_weight_per_channel`, `matmul_quant_i8` |
| `losses_extra.blood` | `kl_div_loss`, `cosine_embedding_loss`, `hinge_loss`, `triplet_margin_loss`, `focal_loss_with_logits`, `label_smoothing_cross_entropy`, `l1_penalty`, `l2_penalty` |
| `init_optim_extra.blood` | `lecun_normal`, `orthogonal_init`, `Adagrad`, `Lion`, `exponential_lr`, `linear_warmup_lr`, `warmup_cosine_lr`, `one_cycle_lr` |
| `serialize.blood` | Versioned little-endian `MLWT` binary codec (`Tensor.to_bytes`/`from_bytes`, `save_tensors`, `load_tensors`) |
| `decomp.blood` | `cholesky`, `solve_linear`, `det`, `inv`, `qr_decomp`, `eigh_jacobi`, `pca_fit_transform` |
| `classical.blood` | `RidgeRegression`, `LogisticRegression`, `KnnClassifier`, `GaussianNb`, `kmeans_fit` |
| `sampling.blood` | `top_k_filter`, `top_p_filter`, `apply_repetition_penalty`, `sample_top_k_top_p`, `KvCache` |
| `tokenizer.blood` | `byte_encode`/`byte_decode`, `WordTokenizer`, `BpeTokenizer` (`train`/`encode`/`decode`) |
| `fft_signal.blood` | `hann_window`, `hamming_window`, `fft_radix2`, `ifft_radix2`, `magnitude_spectrum`, `stft_magnitude` |
| `tiled.blood` | Cache-blocked `matmul_tiled` |
| `data.blood` | `StandardScaler`, `MinMaxScaler`, `one_hot`, `train_val_split` |
| `optim.blood` | `Sgd` (momentum + L2 weight decay), `Adam`, `AdamW` (decoupled weight decay), `RmsProp`, `clip_grad_norm`, `step_lr`, `cosine_annealing_lr` |
| `metrics.blood` | `accuracy`, `binary_accuracy`, `precision_recall_f1`, `confusion_matrix`, `rmse`, `r2_score`, `shuffled_indices`, `select_rows` |
