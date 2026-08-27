"""Integration coverage for the Cohere / Command-R TransformerBridge adapter.

The public tiny checkpoint uses ``logit_scale=0.125`` rather than Command-R's
default 0.0625, so a missing config passthrough or weight fold is observable in
CI. A synthetic Cohere model separately exercises the optional QK-normalization
path that the tiny checkpoint does not enable.
"""

from typing import Any

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import (
    AutoModelForCausalLM,
    CohereConfig,
    CohereForCausalLM,
    PreTrainedTokenizerFast,
)

from transformer_lens.model_bridge.bridge import TransformerBridge


MODEL = "trl-internal-testing/tiny-CohereForCausalLM"
TOKENS = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]])
ATOL = 1e-4


@pytest.fixture(scope="module")
def cohere_hf() -> Any:
    """Load the reference under Bridge's fp32 eager-attention contract."""
    return AutoModelForCausalLM.from_pretrained(
        MODEL,
        torch_dtype=torch.float32,
        attn_implementation="eager",
    ).eval()


@pytest.fixture(scope="module")
def cohere_bridge() -> TransformerBridge:
    """Load raw HF weights for Bridge-versus-HF acceptance parity."""
    return TransformerBridge.boot_transformers(MODEL, device="cpu", dtype=torch.float32)


@pytest.fixture(scope="module")
def cohere_bridge_processed() -> TransformerBridge:
    """Run exactly the adapter's logit-scale conversion, without other folding."""
    bridge = TransformerBridge.boot_transformers(MODEL, device="cpu", dtype=torch.float32)
    bridge.process_weights(
        fold_ln=False,
        center_writing_weights=False,
        center_unembed=False,
        fold_value_biases=False,
        refactor_factored_attn_matrices=False,
    )
    return bridge


def _max_abs_diff(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return (actual - expected).abs().max().item()


def _assert_close(name: str, actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.shape == expected.shape, f"{name}: {actual.shape} != {expected.shape}"
    max_diff = _max_abs_diff(actual, expected)
    assert max_diff <= ATOL, f"{name}: HF max diff = {max_diff:.6f}"


def _capture_hf_activations(
    hf_model: Any, tokens: torch.Tensor
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Capture the HF values corresponding to the Bridge acceptance hooks."""
    captured: dict[str, torch.Tensor] = {}

    def capture_resid_pre(_module: Any, args: tuple[Any, ...]) -> None:
        captured["blocks.0.hook_resid_pre"] = args[0].detach()

    def capture_final_resid(_module: Any, _args: tuple[Any, ...], output: Any) -> None:
        captured["blocks.1.hook_resid_post"] = output[0].detach()

    handles = [
        hf_model.model.layers[0].register_forward_pre_hook(capture_resid_pre),
        hf_model.model.layers[-1].register_forward_hook(capture_final_resid),
    ]
    try:
        with torch.no_grad():
            output = hf_model(tokens, output_attentions=True, return_dict=True)
    finally:
        for handle in handles:
            handle.remove()

    assert output.attentions is not None, "eager HF reference did not return attention patterns"
    captured["blocks.0.attn.hook_pattern"] = output.attentions[0].detach()
    return output.logits, captured


class TestCohereAcceptanceParity:
    """Compare both final logits and failure-localizing intermediate activations."""

    def test_fp32_logits_and_activations_match_hf(
        self, cohere_bridge: TransformerBridge, cohere_hf: Any
    ) -> None:
        hf_logits, hf_activations = _capture_hf_activations(cohere_hf, TOKENS)
        with torch.no_grad():
            bridge_logits, bridge_cache = cohere_bridge.run_with_cache(TOKENS)

        _assert_close("logits", bridge_logits, hf_logits)
        for name, hf_activation in hf_activations.items():
            assert name in bridge_cache, f"Bridge did not cache {name}"
            _assert_close(name, bridge_cache[name], hf_activation)


class TestCohereWeightConversion:
    """Verify the logit-scale conversion with a post-conversion forward pass."""

    def test_logit_scale_is_propagated_and_folded(
        self, cohere_bridge_processed: TransformerBridge, cohere_hf: Any
    ) -> None:
        logit_scale = getattr(cohere_bridge_processed.cfg, "logit_scale")
        assert logit_scale == pytest.approx(cohere_hf.config.logit_scale)
        assert logit_scale == pytest.approx(0.125)

        expected = cohere_hf.lm_head.weight.detach() * logit_scale
        actual = cohere_bridge_processed.unembed.original_component.weight
        max_diff = _max_abs_diff(actual, expected)
        assert max_diff <= 1e-5, f"unembed.weight scale mismatch: {max_diff:.6f}"

    def test_processed_bridge_logits_match_hf(
        self, cohere_bridge_processed: TransformerBridge, cohere_hf: Any
    ) -> None:
        with torch.no_grad():
            processed_logits = cohere_bridge_processed(TOKENS)
            hf_logits = cohere_hf(TOKENS).logits
        _assert_close("processed logits", processed_logits, hf_logits)

    def test_tied_embedding_is_not_scaled(
        self, cohere_bridge_processed: TransformerBridge, cohere_hf: Any
    ) -> None:
        max_diff = _max_abs_diff(
            cohere_bridge_processed.embed.W_E,
            cohere_hf.model.embed_tokens.weight.detach(),
        )
        assert max_diff <= 1e-6, f"embed.weight changed during logit-scale folding: {max_diff:.6f}"


def _synthetic_cohere_tokenizer(model_dir: Any) -> PreTrainedTokenizerFast:
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            WordLevel({"<pad>": 0, "<bos>": 1, "<eos>": 2, "<unk>": 3}, unk_token="<unk>")
        ),
        pad_token="<pad>",
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
    )
    tokenizer.save_pretrained(model_dir)
    tokenizer.init_kwargs["name_or_path"] = str(model_dir)
    return tokenizer


class TestCohereQKNorm:
    """Exercise the optional QK-norm modules absent from the tiny checkpoint."""

    def test_qk_norm_model_matches_hf(self, tmp_path: Any) -> None:
        tokenizer = _synthetic_cohere_tokenizer(tmp_path)
        config = CohereConfig(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=32,
            use_qk_norm=True,
        )
        config.architectures = ["CohereForCausalLM"]
        hf_model = CohereForCausalLM(config).eval()
        bridge = TransformerBridge.boot_transformers(
            str(tmp_path),
            hf_model=hf_model,
            tokenizer=tokenizer,
            device="cpu",
            dtype=torch.float32,
        )

        assert hf_model.model.layers[0].self_attn.q_norm is not None
        assert hf_model.model.layers[0].self_attn.k_norm is not None
        with torch.no_grad():
            bridge_logits = bridge(TOKENS[:, :4])
            hf_logits = hf_model(TOKENS[:, :4]).logits
        _assert_close("QK-norm logits", bridge_logits, hf_logits)
