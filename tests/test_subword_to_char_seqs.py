import runpy
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from soft_metrics.subword_to_char_seqs import (
    efficient_subword_to_char,
    naive_subword_to_char,
    token_to_char_probs,
    top_p_sample_sequences,
)


script = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts/10-sampled_vs_exact.py"))


def enumerate_paths(probabilities, eos=0):
    paths, weights = [], []

    def visit(path, weight):
        if len(path) == len(probabilities) or (path and path[-1] == eos):
            paths.append(torch.tensor(path, dtype=torch.long))
            weights.append(weight)
            return
        for token in range(probabilities.shape[1]):
            visit(path + [token], weight * probabilities[len(path), token])

    visit([], probabilities.new_ones(()))
    return paths, weights


class CharacterMarginalTests(unittest.TestCase):
    def setUp(self):
        self.vocabulary, self.mapping = script["build_char_vocab"](
            {"<eos>": 0, "zu": 1, "zur": 2}
        )
        self.size = len(self.vocabulary)

    def test_token_endings_preserve_sequence_probability(self):
        probabilities = torch.tensor([[0.1, 0.4, 0.5]], dtype=torch.float64)
        paths = [torch.tensor([i]) for i in range(3)]
        lattices = token_to_char_probs(probabilities, paths, self.mapping, self.size)
        for token, lattice in enumerate(lattices):
            ids = torch.tensor(self.mapping[token])
            product = lattice[torch.arange(len(ids)), ids].prod()
            torch.testing.assert_close(product, probabilities[0, token])

    def test_ambiguous_mapping_has_actionable_error(self):
        with self.assertRaisesRegex(ValueError, "end-of-token"):
            token_to_char_probs(
                torch.tensor([[0.4, 0.6]]), [torch.tensor([0])], [(0,), (0, 1)], 2
            )

    def test_dp_and_weighted_lattices_match_exhaustive_sequences_and_gradients(self):
        logits = torch.tensor(
            [[0.2, 0.3, 0.5], [0.4, 0.35, 0.25]],
            dtype=torch.float64,
        ).log().requires_grad_()
        probabilities = logits.softmax(-1)
        paths, weights = enumerate_paths(probabilities)
        length = len(probabilities) * max(map(len, self.mapping.values()))
        enumerated = probabilities.new_zeros((length, self.size))
        for path, weight in zip(paths, weights):
            chars = [char for token in path.tolist() for char in self.mapping[token]]
            one_hot = F.one_hot(torch.tensor(chars), self.size).to(probabilities)
            enumerated = enumerated + weight * F.pad(one_hot, (0, 0, 0, length - len(chars)))
        exact = naive_subword_to_char(
            probabilities, paths, self.mapping, self.size, normalize=False, eos_token_id=0
        )
        lattices = token_to_char_probs(probabilities, paths, self.mapping, self.size)
        weighted = sum(weight * F.pad(lattice, (0, 0, 0, length - len(lattice)))
                       for weight, lattice in zip(weights, lattices))
        torch.testing.assert_close(exact, enumerated)
        torch.testing.assert_close(weighted, enumerated)
        # Compare derivatives on normalized probabilities, as used by the API.
        coefficients = torch.arange(exact.numel(), dtype=exact.dtype).reshape_as(exact).sin()
        gradients = [torch.autograd.grad((value * coefficients).sum(), logits,
                                        retain_graph=True)[0]
                     for value in (exact, enumerated, weighted)]
        torch.testing.assert_close(gradients[0], gradients[1])
        torch.testing.assert_close(gradients[2], gradients[1])

    def test_eos_stops_exact_paths(self):
        result = naive_subword_to_char(
            torch.full((2, 2), 0.5), [], [(0,), (1,)], 2,
            normalize=False, eos_token_id=0,
        )
        torch.testing.assert_close(result, torch.tensor([[0.5, 0.5], [0.25, 0.25]]))

    def test_exact_paths_continue_without_eos(self):
        result = naive_subword_to_char(
            torch.full((2, 2), 0.5), [], [(0,), (1,)], 2, normalize=False
        )
        torch.testing.assert_close(result, torch.full((2, 2), 0.5))

    def test_sampler_caps_length_without_forcing_eos(self):
        probabilities = torch.tensor([[0.0, 1.0]] * 3)
        for eos in (None, 0):
            paths = top_p_sample_sequences(probabilities, 1.0, 3, eos_token_id=eos, L=1)
            self.assertTrue(all(path.tolist() == [1] for path in paths))
        paths = top_p_sample_sequences(probabilities, 1.0, 2, L=0)
        self.assertTrue(all(path.numel() == 0 for path in paths))

    def test_sampling_agrees_with_exact_position_masses(self):
        probabilities = torch.tensor([[0.2, 0.3, 0.5], [0.4, 0.35, 0.25]])
        paths = top_p_sample_sequences(
            probabilities, 1.0, 4000, eos_token_id=0,
            generator=torch.Generator().manual_seed(17),
        )
        approx = efficient_subword_to_char(
            probabilities, paths, self.mapping, self.size, normalize=False
        )
        exact = naive_subword_to_char(
            probabilities, paths, self.mapping, self.size, normalize=False, eos_token_id=0
        )
        approx = F.pad(approx, (0, 0, 0, len(exact) - len(approx)))
        torch.testing.assert_close(approx, exact, atol=0.025, rtol=0)

    def test_kl_direction(self):
        approx = torch.tensor([[0.8, 0.2]])
        exact = torch.tensor([[0.5, 0.5]])
        expected = (exact * (exact.log() - approx.log())).sum()
        torch.testing.assert_close(script["position_kl"](approx, exact), expected)

    def test_kl_empty_inputs(self):
        empty = torch.empty((0, 2), requires_grad=True)
        result = script["position_kl"](empty, empty)
        torch.testing.assert_close(result, torch.tensor(0.0))
        self.assertEqual(torch.autograd.grad(result, empty)[0].shape, empty.shape)

    def test_kl_includes_missing_positions_and_has_finite_gradients(self):
        approx = torch.tensor([[1.0, 0.0]], requires_grad=True)
        exact = torch.tensor([[1.0, 0.0], [0.0, 0.5]], requires_grad=True)
        kl = script["position_kl"](approx, exact)
        self.assertGreater(kl.item(), 0.3)
        for gradient in torch.autograd.grad(kl, (approx, exact)):
            self.assertTrue(torch.isfinite(gradient).all())
        torch.testing.assert_close(script["position_kl"](exact, exact), torch.tensor(0.0))


if __name__ == "__main__":
    unittest.main()
