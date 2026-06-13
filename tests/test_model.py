"""Tests for model configuration and initialization."""

import pytest
import torch

from is_futo_llm.model import create_config, create_model, count_parameters


class TestModelConfig:
    def test_vocab_size(self):
        config = create_config()
        assert config.vocab_size == 15008

    def test_hidden_size(self):
        config = create_config()
        assert config.hidden_size == 512

    def test_num_layers(self):
        config = create_config()
        assert config.num_hidden_layers == 10

    def test_num_heads(self):
        config = create_config()
        assert config.num_attention_heads == 8

    def test_tied_embeddings(self):
        config = create_config()
        assert config.tie_word_embeddings is True

    def test_max_position(self):
        config = create_config()
        assert config.max_position_embeddings == 512


class TestModel:
    @pytest.fixture(scope="class")
    def model(self):
        return create_model()

    def test_param_count_reasonable(self, model):
        params = count_parameters(model)
        # With tied embeddings and 10 layers, should be ~28-40M unique params
        assert 20_000_000 < params["unique"] < 50_000_000

    def test_tied_embeddings_shared(self, model):
        # With tie_word_embeddings=True, lm_head.weight IS embed_tokens.weight
        assert model.lm_head.weight is model.model.embed_tokens.weight

    def test_forward_pass(self, model):
        model.eval()
        input_ids = torch.randint(0, 15008, (1, 32))
        with torch.no_grad():
            output = model(input_ids)
        assert output.logits.shape == (1, 32, 15008)

    def test_logit_dims(self, model):
        model.eval()
        input_ids = torch.randint(0, 15008, (2, 64))
        with torch.no_grad():
            output = model(input_ids)
        assert output.logits.shape == (2, 64, 15008)
