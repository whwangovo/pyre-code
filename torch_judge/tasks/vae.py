"""VAE Loss (reparameterization + negative ELBO) task."""

TASK = {
    "title": "VAE Loss (Reparameterization + ELBO)",
    "title_zh": "VAE 损失（重参数化 + ELBO）",
    "difficulty": "Medium",
    "description_en": "Implement the training loss of a Variational Autoencoder (VAE), the model whose latent space Stable Diffusion runs in.\n\nThe encoder maps an input `x` to a diagonal Gaussian `q(z|x) = N(μ, σ²)`, given as `mu` and `logvar = log σ²`. To keep sampling differentiable, draw `z` with the **reparameterization trick** `z = μ + σ · ε`, `ε ~ N(0, I)`; `ε` is passed in so the result is deterministic. The decoder turns `z` into Bernoulli logits for `x`. The loss is the negative ELBO: reconstruction error plus the KL divergence from the prior `N(0, I)`.\n\n**Signature:** `vae_loss(x, mu, logvar, decoder, eps) -> Tensor`\n\n**Parameters:**\n- `x` — targets in [0, 1], shape (B, D)\n- `mu`, `logvar` — encoder outputs, shape (B, Z)\n- `decoder` — callable mapping `z` (B, Z) to logits (B, D)\n- `eps` — standard normal noise, shape (B, Z)\n\n**Returns:** scalar loss\n\n**Formula:**\n- `z = mu + exp(0.5 * logvar) * eps`\n- Reconstruction: binary cross-entropy between `sigmoid(decoder(z))` and `x`, summed over D (compute it from the logits so large logits stay finite)\n- KL: `-0.5 * Σ_Z (1 + logvar - mu² - exp(logvar))`\n- Loss: mean over the batch of (reconstruction + KL)",
    "description_zh": "实现变分自编码器（VAE）的训练损失。Stable Diffusion 就是在 VAE 的潜空间里做扩散的。\n\n编码器把输入 `x` 映射为对角高斯分布 `q(z|x) = N(μ, σ²)`，以 `mu` 和 `logvar = log σ²` 给出。为了让采样可导，用**重参数化技巧** `z = μ + σ · ε`（`ε ~ N(0, I)`）得到 `z`；`ε` 由参数传入，结果因此是确定的。解码器把 `z` 变成 `x` 的伯努利 logits。损失是负 ELBO：重建误差加上与先验 `N(0, I)` 的 KL 散度。\n\n**签名:** `vae_loss(x, mu, logvar, decoder, eps) -> Tensor`\n\n**参数:**\n- `x` — 取值在 [0, 1] 的目标，形状 (B, D)\n- `mu`, `logvar` — 编码器输出，形状 (B, Z)\n- `decoder` — 可调用对象，把 `z` (B, Z) 映射为 logits (B, D)\n- `eps` — 标准正态噪声，形状 (B, Z)\n\n**返回:** 标量损失\n\n**公式:**\n- `z = mu + exp(0.5 * logvar) * eps`\n- 重建项：`sigmoid(decoder(z))` 与 `x` 的二元交叉熵，在 D 维上求和（直接从 logits 计算，logits 很大时也不会溢出）\n- KL 项：`-0.5 * Σ_Z (1 + logvar - mu² - exp(logvar))`\n- 损失：对 batch 取（重建项 + KL 项）的平均",
    "function_name": "vae_loss",
    "hint": "z = mu + torch.exp(0.5 * logvar) * eps  (σ = exp(logvar / 2), not exp(logvar))\nrecon = F.binary_cross_entropy_with_logits(decoder(z), x, reduction='none').sum(-1)\nkl = -0.5 * (1 + logvar - mu**2 - logvar.exp()).sum(-1)\nreturn (recon + kl).mean()",
    "hint_zh": "z = mu + torch.exp(0.5 * logvar) * eps（σ = exp(logvar / 2)，不是 exp(logvar)）\nrecon = F.binary_cross_entropy_with_logits(decoder(z), x, reduction='none').sum(-1)\nkl = -0.5 * (1 + logvar - mu**2 - logvar.exp()).sum(-1)\nreturn (recon + kl).mean()",
    "tests": [
        {
            "name": "Returns scalar",
            "code": """
import torch
torch.manual_seed(0)
B, D, Z = 4, 10, 3
W = torch.randn(Z, D)
loss = {fn}(torch.rand(B, D), torch.randn(B, Z), torch.randn(B, Z), lambda z: z @ W, torch.randn(B, Z))
assert loss.shape == (), f'Expected scalar, got shape {loss.shape}'
""",
        },
        {
            "name": "Prior posterior and zero logits give D * log 2",
            "code": """
import torch, math
B, D, Z = 5, 12, 4
x = torch.rand(B, D)
loss = {fn}(x, torch.zeros(B, Z), torch.zeros(B, Z), lambda z: torch.zeros(z.shape[0], D), torch.randn(B, Z))
# KL(N(0, I) || N(0, I)) = 0 and BCE(sigmoid(0) = 0.5, x) = log 2 for every element
assert torch.allclose(loss, torch.tensor(D * math.log(2.0)), atol=1e-5), f'Expected {D * math.log(2.0):.4f}, got {loss.item():.4f}'
""",
        },
        {
            "name": "Samples z with the reparameterization trick",
            "code": """
import torch
torch.manual_seed(1)
B, D, Z = 3, 6, 2
mu, logvar, eps = torch.randn(B, Z), torch.randn(B, Z), torch.randn(B, Z)
seen = []
def decoder(z):
    seen.append(z.detach().clone())
    return torch.zeros(z.shape[0], D)
{fn}(torch.rand(B, D), mu, logvar, decoder, eps)
assert len(seen) == 1, f'decoder should be called once, was called {len(seen)} times'
expected = mu + torch.exp(0.5 * logvar) * eps
assert torch.allclose(seen[0], expected, atol=1e-5), 'z should be mu + exp(0.5 * logvar) * eps'
""",
        },
        {
            "name": "Matches the negative ELBO",
            "code": """
import torch
import torch.nn.functional as F
torch.manual_seed(2)
B, D, Z = 8, 16, 4
x = (torch.rand(B, D) > 0.5).float()
mu, logvar, eps = torch.randn(B, Z), torch.randn(B, Z) * 0.5, torch.randn(B, Z)
W, b = torch.randn(Z, D), torch.randn(D)
decoder = lambda z: z @ W + b
z = mu + torch.exp(0.5 * logvar) * eps
recon = F.binary_cross_entropy_with_logits(decoder(z), x, reduction='none').sum(-1)
kl = -0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(-1)
ref = (recon + kl).mean()
out = {fn}(x, mu, logvar, decoder, eps)
assert torch.allclose(out, ref, atol=1e-4), f'Expected {ref.item():.4f}, got {out.item():.4f}'
""",
        },
        {
            "name": "Gradients reach mu and logvar through z",
            "code": """
import torch
import torch.nn.functional as F
torch.manual_seed(3)
B, D, Z = 4, 8, 3
x = torch.rand(B, D)
W = torch.randn(Z, D)
eps = torch.randn(B, Z)
mu0, logvar0 = torch.randn(B, Z), torch.randn(B, Z) * 0.5
mu, logvar = mu0.clone().requires_grad_(), logvar0.clone().requires_grad_()
{fn}(x, mu, logvar, lambda z: z @ W, eps).backward()
rmu, rlv = mu0.clone().requires_grad_(), logvar0.clone().requires_grad_()
z = rmu + torch.exp(0.5 * rlv) * eps
recon = F.binary_cross_entropy_with_logits(z @ W, x, reduction='none').sum(-1)
kl = -0.5 * (1 + rlv - rmu ** 2 - rlv.exp()).sum(-1)
(recon + kl).mean().backward()
assert mu.grad is not None and logvar.grad is not None, 'mu and logvar need gradients'
assert torch.allclose(mu.grad, rmu.grad, atol=1e-5), 'mu.grad is wrong: is z detached from mu?'
assert torch.allclose(logvar.grad, rlv.grad, atol=1e-5), 'logvar.grad is wrong: is z detached from logvar?'
""",
        },
        {
            "name": "Large logits stay finite",
            "code": """
import torch
B, D, Z = 2, 4, 2
x = torch.tensor([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]])
logits = torch.tensor([[200.0, -200.0, -200.0, 200.0], [-200.0, 200.0, 200.0, -200.0]])
loss = {fn}(x, torch.zeros(B, Z), torch.zeros(B, Z), lambda z: logits, torch.zeros(B, Z))
assert torch.isfinite(loss), f'Loss should be finite, got {loss.item()}'
assert torch.allclose(loss, torch.tensor(400.0), atol=1e-3), f'Expected 400 (two wrong logits of size 200 per sample), got {loss.item():.4f}'
""",
        },
    ],
    "solution": '''def vae_loss(x, mu, logvar, decoder, eps):
    z = mu + torch.exp(0.5 * logvar) * eps  # reparameterization: the noise carries no gradient
    recon = F.binary_cross_entropy_with_logits(decoder(z), x, reduction='none').sum(-1)
    kl = -0.5 * (1 + logvar - mu ** 2 - logvar.exp()).sum(-1)
    return (recon + kl).mean()''',
    "demo": """torch.manual_seed(0)
B, D, Z = 4, 16, 2
x = torch.rand(B, D)
W = torch.randn(Z, D)
mu, logvar = torch.zeros(B, Z), torch.zeros(B, Z)
print('loss at the prior:', vae_loss(x, mu, logvar, lambda z: z @ W, torch.randn(B, Z)).item())
mu = torch.randn(B, Z) * 3
print('loss far from the prior:', vae_loss(x, mu, logvar, lambda z: z @ W, torch.randn(B, Z)).item())""",
}
