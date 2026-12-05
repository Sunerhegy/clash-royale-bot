"""Small learning policy: a neural net decides which card to play (placement stays rule-based, see placement.py).

Besides elixir and own hand the policy sees 4 coarse board features (see BOARD_FEATURE_DIM): number of own/enemy
troops, average own/enemy tower HP. Enough to tell "enemy attacks, defend" from "empty board, push"; how well it
learns that depends on training data (behaviour cloning) and REINFORCE experience.

Training via REINFORCE (policy gradient): after every match the total reward (+1 win, -1 loss) is applied to all
actions of the match and one gradient step is taken. The simplest form of RL without a critic/value net: learns
slower than PPO, but needs no per-move reward, only the match end.
"""

from __future__ import annotations

import os

import filelock
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config

# The checkpoint is shared on purpose by several learn.py processes running at the same time (one account per
# process, all train the same policy). Without protection two simultaneous torch.save() calls could corrupt the
# file. A simple lock file serialises only the write itself (milliseconds), not the match loop; real sync happens
# because every process reloads the current checkpoint at EVERY match start (see learn.py). That is eventually
# consistent per match, which is enough for REINFORCE (one update per match).
_CHECKPOINT_LOCK_PATH = config.POLICY_CHECKPOINT_PATH + ".lock"

CARD_VOCAB = sorted(config.CARD_COSTS.keys())  # fixed order for the input/output indices
NUM_CARDS = len(CARD_VOCAB)
SKIP_ACTION = NUM_CARDS  # last action = "play no card"
# Reihenfolge: [eigene Truppenzahl, gegnerische Truppenzahl, eigene Turm-HP
# (Schnitt), gegnerische Turm-HP (Schnitt)] -- alle 0..1 normiert.
BOARD_FEATURE_DIM = 4
STATE_DIM = 1 + NUM_CARDS + BOARD_FEATURE_DIM  # elixir + multi-hot Hand + Spielfeld-Merkmale

# Troop count from which more troops make no extra difference (normalisation cap); more than 5
# simultaneous units are rare and the exact number above hardly matters for the decision.
_MAX_TROOP_COUNT_FOR_NORM = 5.0


class PolicyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STATE_DIM, 32),
            nn.ReLU(),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, NUM_CARDS + 1),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


def _default_board_features() -> tuple[float, float, float, float]:
    """Neutral values when no troop detector is active or a recording predates this extension (see
    train_behavior_cloning.py): 'nothing visible, towers full'.
    """
    return (0.0, 0.0, 1.0, 1.0)


def board_features_from_state(game_state) -> tuple[float, float, float, float]:
    """Converts a GameState (see state.py) into the 4 compact features the policy sees in addition to
    elixir+hand. game_state=None (no troop detector) -> neutral defaults.
    """
    if game_state is None:
        return _default_board_features()

    own_n = min(len(game_state.own_troops), _MAX_TROOP_COUNT_FOR_NORM) / _MAX_TROOP_COUNT_FOR_NORM
    enemy_n = min(len(game_state.enemy_troops), _MAX_TROOP_COUNT_FOR_NORM) / _MAX_TROOP_COUNT_FOR_NORM

    own_hp = [hp for slot, hp in game_state.tower_hp.items() if slot.startswith("own")]
    enemy_hp = [hp for slot, hp in game_state.tower_hp.items() if slot.startswith("enemy")]
    own_hp_avg = sum(own_hp) / len(own_hp) if own_hp else 1.0
    enemy_hp_avg = sum(enemy_hp) / len(enemy_hp) if enemy_hp else 1.0

    return (own_n, enemy_n, own_hp_avg, enemy_hp_avg)


def build_state(
    elixir: float, hand: list[str], board_features: tuple[float, float, float, float] | None = None
) -> torch.Tensor:
    vec = torch.zeros(STATE_DIM)
    vec[0] = elixir / 10.0
    for name in hand:
        if name in CARD_VOCAB:
            vec[1 + CARD_VOCAB.index(name)] = 1.0
    bf = board_features if board_features is not None else _default_board_features()
    vec[1 + NUM_CARDS : 1 + NUM_CARDS + BOARD_FEATURE_DIM] = torch.tensor(bf)
    return vec


def select_action(
    model: PolicyNet, elixir: float, hand: list[str], board_features: tuple[float, float, float, float] | None = None
) -> tuple[int, torch.Tensor, str | None]:
    """Picks an action by masked softmax: only cards in hand AND affordable may be chosen (plus always 'skip').
    Returns (action_index, log_prob, card name or None).
    """
    state = build_state(elixir, hand, board_features)
    logits = model(state)

    mask = torch.full((NUM_CARDS + 1,), float("-inf"))
    mask[SKIP_ACTION] = 0.0
    for name in hand:
        if name in CARD_VOCAB and config.CARD_COSTS[name] <= elixir:
            mask[CARD_VOCAB.index(name)] = 0.0

    masked_logits = logits + mask
    dist = torch.distributions.Categorical(logits=masked_logits)
    action = dist.sample()
    log_prob = dist.log_prob(action)

    action_idx = int(action.item())
    card_name = CARD_VOCAB[action_idx] if action_idx != SKIP_ACTION else None
    return action_idx, log_prob, card_name


def action_probabilities(
    model: PolicyNet, elixir: float, hand: list[str], board_features: tuple[float, float, float, float] | None = None
) -> dict[str, float]:
    """For the dashboard: probability per possible action (affordable hand cards + 'skip'), so it is clear WHY
    the policy chose one card and not another.
    """
    state = build_state(elixir, hand, board_features)
    with torch.no_grad():
        logits = model(state)

    mask = torch.full((NUM_CARDS + 1,), float("-inf"))
    mask[SKIP_ACTION] = 0.0
    for name in hand:
        if name in CARD_VOCAB and config.CARD_COSTS[name] <= elixir:
            mask[CARD_VOCAB.index(name)] = 0.0

    probs = F.softmax(logits + mask, dim=0)
    result = {}
    for i, name in enumerate(CARD_VOCAB):
        if mask[i] == 0.0:
            result[name] = float(probs[i])
    result["skip"] = float(probs[SKIP_ACTION])
    return result


def reinforce_update(model: PolicyNet, optimizer: torch.optim.Optimizer, log_probs: list[torch.Tensor], reward: float) -> float:
    """One training step at match end: all log_probs collected during the match get the same reward
    (win=+1/loss=-1).
    """
    if not log_probs:
        return 0.0
    loss = -reward * torch.stack(log_probs).sum()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return float(loss.item())


# REINFORCE learning rate deliberately low: after behaviour cloning pre-training (see
# train_behavior_cloning.py) a high rate would wash out the trained behaviour after a few match results
# (noise with only +1/-1 reward per match). REINFORCE should only fine-tune here.
REINFORCE_LR = 1e-4


def load_or_create(path: str = config.POLICY_CHECKPOINT_PATH) -> tuple[PolicyNet, torch.optim.Optimizer, int]:
    model = PolicyNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=REINFORCE_LR)
    episode = 0
    if os.path.exists(path):
        lock_path = path + ".lock" if path != config.POLICY_CHECKPOINT_PATH else _CHECKPOINT_LOCK_PATH
        with filelock.FileLock(lock_path, timeout=10):
            checkpoint = torch.load(path, weights_only=True)
        try:
            model.load_state_dict(checkpoint["model"])
            optimizer.load_state_dict(checkpoint["optimizer"])
        except RuntimeError:
            # Old checkpoint has a smaller STATE_DIM (before the field features, see module docstring), so the input
            # layer is incompatible. Instead of discarding everything: KEEP the weights for elixir+hand columns, only
            # the new field columns stay randomly initialised. The behaviour cloning training is not lost.
            old_state = checkpoint["model"]
            old_w = old_state["net.0.weight"]  # (32, alte_STATE_DIM)
            old_b = old_state["net.0.bias"]
            altes_vokabular_eingang = checkpoint.get("card_vocab")
            with torch.no_grad():
                # MAP THE INPUT BY NAME.
                #
                # The old columns used to be copied in order. But the hand is ALPHABETICAL by card name in the input (see
                # build_state): when a card is added, all hand columns after it shift and the four board features land on card
                # columns. The output was already mapped by name, the input was not.
                if (altes_vokabular_eingang is not None
                        and old_w.shape[1] == 1 + len(altes_vokabular_eingang) + BOARD_FEATURE_DIM):
                    n_alt = len(altes_vokabular_eingang)
                    model.net[0].weight[:, 0] = old_w[:, 0]                      # Elixir
                    for alt_i, name in enumerate(altes_vokabular_eingang):
                        if name in CARD_VOCAB:
                            model.net[0].weight[:, 1 + CARD_VOCAB.index(name)] = old_w[:, 1 + alt_i]
                    model.net[0].weight[:, 1 + NUM_CARDS:] = old_w[:, 1 + n_alt:]  # Spielfeld
                else:
                    model.net[0].weight[:, : old_w.shape[1]] = old_w
                model.net[0].bias.copy_(old_b)
                model.net[2].weight.copy_(old_state["net.2.weight"])
                model.net[2].bias.copy_(old_state["net.2.bias"])

                # Output layer: one row per card plus one for "skip".
                #
                # When a card is added to the deck this layer grows, and the rows must NOT be copied in order. CARD_VOCAB is sorted
                # alphabetically, so a new card shifts everything after it; blind copying would hand the learned weights of one
                # card to another.
                #
                # So rows are mapped by NAME. Newer checkpoints carry their vocabulary (see save()); for older ones it is rebuilt
                # from today's vocabulary minus the known additions.
                alt_w, alt_b = old_state["net.4.weight"], old_state["net.4.bias"]
                altes_vokabular = checkpoint.get("card_vocab")
                if altes_vokabular is None:
                    NEUZUGAENGE = ("hog_rider",)  # added later
                    altes_vokabular = [c for c in CARD_VOCAB if c not in NEUZUGAENGE]

                if len(altes_vokabular) + 1 == alt_w.shape[0]:
                    uebernommen = 0
                    for alt_index, name in enumerate(altes_vokabular):
                        if name in CARD_VOCAB:
                            neu_index = CARD_VOCAB.index(name)
                            model.net[4].weight[neu_index] = alt_w[alt_index]
                            model.net[4].bias[neu_index] = alt_b[alt_index]
                            uebernommen += 1
                    # last row is 'skip' in both vocabularies
                    model.net[4].weight[-1] = alt_w[-1]
                    model.net[4].bias[-1] = alt_b[-1]
                    print(f"Policy-Checkpoint angepasst: {uebernommen} von "
                          f"{len(altes_vokabular)} Karten uebernommen, "
                          f"{len(CARD_VOCAB) - uebernommen} neu initialisiert")
                else:
                    # Vocabulary does not match the shape: better start over visibly than carry wrongly mapped weights.
                    print("Policy-Ausgabeschicht passt nicht zum Checkpoint - "
                          "wird neu initialisiert")
        episode = checkpoint.get("episode", 0)
    return model, optimizer, episode


def save(model: PolicyNet, optimizer: torch.optim.Optimizer, episode: int, path: str = config.POLICY_CHECKPOINT_PATH) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    lock_path = path + ".lock" if path != config.POLICY_CHECKPOINT_PATH else _CHECKPOINT_LOCK_PATH
    with filelock.FileLock(lock_path, timeout=10):
        # Via a temp file + os.replace() (atomic) instead of writing the target directly, so a CONCURRENT
        # load_or_create() (another account process) never catches a half-written file.
        tmp_path = f"{path}.tmp.{os.getpid()}"
        # The card vocabulary goes into the checkpoint. Without it, a later deck change has to guess which output
        # row belongs to which card, and slips as soon as a card is added alphabetically in the middle.
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "episode": episode, "card_vocab": list(CARD_VOCAB)}, tmp_path)
        os.replace(tmp_path, path)
