"""Vectorized American Checkers environment for GPU/MPS/CPU batch simulation.

Matches src/engine/checkers.ts and src/engine/neuralNet.ts exactly:
- 32 dark playable squares, 0..31 top-to-bottom left-to-right.
- (row + col) % 2 == 1 is dark. a1=(7,0)=28, h1=(7,7)=light, b8=(0,1)=0.
- rotate180(sq) = 31 - sq.
- Canonical view: current player is +1 (man) / +2 (king) moving UP toward 0..3.
- Forced captures, mandatory multi-jumps with -3 sentinel, crowning ends turn.
- 136-feature vector & heuristic evaluator match TypeScript identically.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch

NUM_FEATURES = 136
DR = (-1, -1, 1, 1)  # 0: up-left, 1: up-right, 2: down-left, 3: down-right
DC = (-1, 1, -1, 1)
CENTER_SQUARES = (9, 10, 13, 14, 17, 18, 21, 22)


def sq_to_row_col(sq: int) -> tuple[int, int]:
    row = sq >> 2
    col = (sq % 4) * 2 + (1 if row % 2 == 0 else 0)
    return row, col


def rotate180(sq: int) -> int:
    return 31 - sq


def format_pdn_move(path: list[int], is_capture: bool) -> str:
    sep = "x" if is_capture else "-"
    return sep.join(str(s + 1) for s in path)


def _build_lookup_tables(device: torch.device) -> dict[str, torch.Tensor]:
    step_dst = torch.zeros((32, 4), dtype=torch.long)
    step_valid = torch.zeros((32, 4), dtype=torch.bool)
    jump_mid = torch.zeros((32, 4), dtype=torch.long)
    jump_dst = torch.zeros((32, 4), dtype=torch.long)
    jump_valid = torch.zeros((32, 4), dtype=torch.bool)

    rows = torch.zeros(32, dtype=torch.float32)
    is_center = torch.zeros(32, dtype=torch.float32)
    for sq in range(32):
        r, c = sq_to_row_col(sq)
        rows[sq] = float(r)
        if sq in CENTER_SQUARES:
            is_center[sq] = 1.0
        for d in range(4):
            nr, nc = r + DR[d], c + DC[d]
            if 0 <= nr < 8 and 0 <= nc < 8:
                step_dst[sq, d] = nr * 4 + (nc >> 1)
                step_valid[sq, d] = True
            jr, jc = r + 2 * DR[d], c + 2 * DC[d]
            if 0 <= jr < 8 and 0 <= jc < 8:
                jump_mid[sq, d] = nr * 4 + (nc >> 1)
                jump_dst[sq, d] = jr * 4 + (jc >> 1)
                jump_valid[sq, d] = True

    flip_idx = torch.arange(31, -1, -1, dtype=torch.long)
    my_adv = (7.0 - rows) * 0.05
    opp_adv = rows * 0.05
    my_back = torch.zeros(32, dtype=torch.float32)
    my_back[28:32] = 1.0
    opp_back = torch.zeros(32, dtype=torch.float32)
    opp_back[0:4] = 1.0

    # Flatten (32, 4) for single-pass indexing
    src_grid = torch.arange(32, dtype=torch.long).unsqueeze(1).expand(32, 4)

    return {
        "step_dst": step_dst.to(device),
        "step_valid": step_valid.to(device),
        "jump_mid": jump_mid.to(device),
        "jump_dst": jump_dst.to(device),
        "jump_valid": jump_valid.to(device),
        "src_grid": src_grid.to(device),
        "flip_idx": flip_idx.to(device),
        "is_center": is_center.to(device),
        "my_adv": my_adv.to(device),
        "opp_adv": opp_adv.to(device),
        "my_back": my_back.to(device),
        "opp_back": opp_back.to(device),
    }


class VectorizedCheckersEnv:
    """Fully tensorized American Checkers rules & feature extractor."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        t = _build_lookup_tables(device)
        self.step_dst = t["step_dst"]
        self.step_valid = t["step_valid"]
        self.jump_mid = t["jump_mid"]
        self.jump_dst = t["jump_dst"]
        self.jump_valid = t["jump_valid"]
        self.src_grid = t["src_grid"]
        self.flip_idx = t["flip_idx"]
        self.is_center = t["is_center"]
        self.my_adv = t["my_adv"]
        self.opp_adv = t["opp_adv"]
        self.my_back = t["my_back"]
        self.opp_back = t["opp_back"]

        # Valid quiet/jump (sq, d) indices pre-separated for fast indexing
        all_sq = self.src_grid
        self.fwd_step_mask = self.step_valid.clone()
        self.fwd_step_mask[:, 2:] = False
        self.fwd_jump_mask = self.jump_valid.clone()
        self.fwd_jump_mask[:, 2:] = False

        self.step_sq_all = all_sq[self.step_valid]
        self.step_dir_all = torch.arange(4, device=device).unsqueeze(0).expand(32, 4)[self.step_valid]
        self.step_dst_all = self.step_dst[self.step_valid]
        self.step_is_fwd = self.step_dir_all < 2

        self.jump_sq_all = all_sq[self.jump_valid]
        self.jump_dir_all = torch.arange(4, device=device).unsqueeze(0).expand(32, 4)[self.jump_valid]
        self.jump_mid_all = self.jump_mid[self.jump_valid]
        self.jump_dst_all = self.jump_dst[self.jump_valid]
        self.jump_is_fwd = self.jump_dir_all < 2

    def initial_boards(self, batch_size: int) -> torch.Tensor:
        boards = torch.zeros((batch_size, 32), dtype=torch.int8, device=self.device)
        boards[:, 0:12] = -1
        boards[:, 20:32] = 1
        return boards

    def flip_canonical(self, boards: torch.Tensor) -> torch.Tensor:
        """Convert after-move canonical boards to opponent's canonical perspective."""
        return -boards.index_select(1, self.flip_idx)

    @torch.inference_mode()
    def generate_moves(
        self, boards: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate all legal successor canonical boards for a batch of B canonical boards.

        Returns:
            cand_game_idx: int64 [M] index into input boards (0..B-1)
            cand_next_boards: int8 [M, 32] next player's canonical orientation
            cand_is_capture: bool [M]
            cand_is_man_move: bool [M]
        """
        B = boards.shape[0]
        if B == 0:
            empty_i64 = torch.empty(0, dtype=torch.long, device=self.device)
            empty_b = torch.empty((0, 32), dtype=torch.int8, device=self.device)
            empty_bool = torch.empty(0, dtype=torch.bool, device=self.device)
            return empty_i64, empty_b, empty_bool, empty_bool

        j_src = boards[:, self.jump_sq_all]  # [B, K_j]
        j_mid = boards[:, self.jump_mid_all]
        j_dst = boards[:, self.jump_dst_all]

        is_my_piece = (j_src == 1) | (j_src == 2)
        dir_ok = (j_src == 2) | self.jump_is_fwd.unsqueeze(0)
        mid_enemy = (j_mid == -1) | (j_mid == -2)
        dst_empty = j_dst == 0
        j_mask = is_my_piece & dir_ok & mid_enemy & dst_empty  # [B, K_j]

        has_jump = j_mask.any(dim=1)  # [B]

        jump_game_idx_parts: list[torch.Tensor] = []
        jump_next_parts: list[torch.Tensor] = []
        jump_man_parts: list[torch.Tensor] = []

        if has_jump.any():
            b_idx, k_idx = j_mask.nonzero(as_tuple=True)
            src_sq = self.jump_sq_all[k_idx]
            mid_sq = self.jump_mid_all[k_idx]
            dst_sq = self.jump_dst_all[k_idx]

            cur_boards = boards[b_idx].clone()
            row_arange = torch.arange(cur_boards.shape[0], device=self.device)
            piece = cur_boards[row_arange, src_sq]
            was_man = piece == 1
            promoted = was_man & (dst_sq < 4)
            new_piece = torch.where(promoted, torch.full_like(piece, 2), piece)

            cur_boards[row_arange, src_sq] = 0
            cur_boards[row_arange, mid_sq] = -3  # sentinel prevents re-jumping or landing
            cur_boards[row_arange, dst_sq] = new_piece

            active_game = b_idx
            active_sq = dst_sq
            active_boards = cur_boards
            active_was_man = was_man
            active_done_by_promo = promoted

            # Crowning during a jump ends the turn immediately in American Checkers.
            if active_done_by_promo.any():
                fin = active_boards[active_done_by_promo].clone()
                fin[fin == -3] = 0
                jump_game_idx_parts.append(active_game[active_done_by_promo])
                jump_next_parts.append(self.flip_canonical(fin))
                jump_man_parts.append(active_was_man[active_done_by_promo])

                keep = ~active_done_by_promo
                active_game = active_game[keep]
                active_sq = active_sq[keep]
                active_boards = active_boards[keep]
                active_was_man = active_was_man[keep]

            # Continue multi-jumps until no partial jump branch remains
            while active_game.shape[0] > 0:
                N = active_game.shape[0]
                ar = torch.arange(N, device=self.device)
                cur_piece = active_boards[ar, active_sq]  # [N]

                cont_valid = self.jump_valid[active_sq]  # [N, 4]
                cont_mid_sq = self.jump_mid[active_sq]  # [N, 4]
                cont_dst_sq = self.jump_dst[active_sq]  # [N, 4]

                mid_val = active_boards.gather(1, cont_mid_sq)
                dst_val = active_boards.gather(1, cont_dst_sq)

                dir_allowed = torch.ones((N, 4), dtype=torch.bool, device=self.device)
                dir_allowed[:, 2:] = (cur_piece == 2).unsqueeze(1)

                cont_mask = cont_valid & dir_allowed & ((mid_val == -1) | (mid_val == -2)) & (dst_val == 0)
                has_cont = cont_mask.any(dim=1)

                # Terminal jump sequences
                if (~has_cont).any():
                    fin = active_boards[~has_cont].clone()
                    fin[fin == -3] = 0
                    jump_game_idx_parts.append(active_game[~has_cont])
                    jump_next_parts.append(self.flip_canonical(fin))
                    jump_man_parts.append(active_was_man[~has_cont])

                if not has_cont.any():
                    break

                # Expand continuation jumps
                n_idx, d_idx = cont_mask.nonzero(as_tuple=True)
                next_game = active_game[n_idx]
                next_was_man = active_was_man[n_idx]
                old_sq = active_sq[n_idx]
                m_sq = cont_mid_sq[n_idx, d_idx]
                d_sq = cont_dst_sq[n_idx, d_idx]

                next_boards = active_boards[n_idx].clone()
                nr = torch.arange(next_boards.shape[0], device=self.device)
                p = next_boards[nr, old_sq]
                promo = (p == 1) & (d_sq < 4)
                np_val = torch.where(promo, torch.full_like(p, 2), p)

                next_boards[nr, old_sq] = 0
                next_boards[nr, m_sq] = -3
                next_boards[nr, d_sq] = np_val

                if promo.any():
                    fin = next_boards[promo].clone()
                    fin[fin == -3] = 0
                    jump_game_idx_parts.append(next_game[promo])
                    jump_next_parts.append(self.flip_canonical(fin))
                    jump_man_parts.append(next_was_man[promo])

                    keep = ~promo
                    active_game = next_game[keep]
                    active_sq = d_sq[keep]
                    active_boards = next_boards[keep]
                    active_was_man = next_was_man[keep]
                else:
                    active_game = next_game
                    active_sq = d_sq
                    active_boards = next_boards
                    active_was_man = next_was_man

        step_game_idx = torch.empty(0, dtype=torch.long, device=self.device)
        step_next_boards = torch.empty((0, 32), dtype=torch.int8, device=self.device)
        step_is_man = torch.empty(0, dtype=torch.bool, device=self.device)

        no_jump_mask = ~has_jump
        if no_jump_mask.any():
            nj_games = no_jump_mask.nonzero(as_tuple=False).squeeze(1)
            nj_boards = boards[nj_games]  # [B_nj, 32]

            s_src = nj_boards[:, self.step_sq_all]
            s_dst = nj_boards[:, self.step_dst_all]

            is_my = (s_src == 1) | (s_src == 2)
            dir_ok = (s_src == 2) | self.step_is_fwd.unsqueeze(0)
            s_mask = is_my & dir_ok & (s_dst == 0)

            if s_mask.any():
                local_b, k_idx = s_mask.nonzero(as_tuple=True)
                step_game_idx = nj_games[local_b]
                src_sq = self.step_sq_all[k_idx]
                dst_sq = self.step_dst_all[k_idx]

                nb = nj_boards[local_b].clone()
                ar = torch.arange(nb.shape[0], device=self.device)
                p = nb[ar, src_sq]
                was_man = p == 1
                promo = was_man & (dst_sq < 4)
                np_val = torch.where(promo, torch.full_like(p, 2), p)
                nb[ar, src_sq] = 0
                nb[ar, dst_sq] = np_val

                step_next_boards = self.flip_canonical(nb)
                step_is_man = was_man

        parts_g = jump_game_idx_parts + ([step_game_idx] if step_game_idx.numel() > 0 else [])
        parts_b = jump_next_parts + ([step_next_boards] if step_next_boards.numel() > 0 else [])
        parts_c = [
            torch.ones(g.shape[0], dtype=torch.bool, device=self.device) for g in jump_game_idx_parts
        ] + (
            [torch.zeros(step_game_idx.shape[0], dtype=torch.bool, device=self.device)]
            if step_game_idx.numel() > 0
            else []
        )
        parts_m = jump_man_parts + ([step_is_man] if step_is_man.numel() > 0 else [])

        if not parts_g:
            empty_i64 = torch.empty(0, dtype=torch.long, device=self.device)
            empty_b = torch.empty((0, 32), dtype=torch.int8, device=self.device)
            empty_bool = torch.empty(0, dtype=torch.bool, device=self.device)
            return empty_i64, empty_b, empty_bool, empty_bool

        return (
            torch.cat(parts_g, dim=0),
            torch.cat(parts_b, dim=0),
            torch.cat(parts_c, dim=0),
            torch.cat(parts_m, dim=0),
        )

    @torch.inference_mode()
    def extract_features(self, canonical_boards: torch.Tensor) -> torch.Tensor:
        """Extract exact 136-feature float32 vector matching src/engine/neuralNet.ts."""
        my_men = (canonical_boards == 1).float()
        my_kings = (canonical_boards == 2).float()
        opp_men = (canonical_boards == -1).float()
        opp_kings = (canonical_boards == -2).float()

        my_men_c = my_men.sum(dim=1, keepdim=True)
        my_kings_c = my_kings.sum(dim=1, keepdim=True)
        opp_men_c = opp_men.sum(dim=1, keepdim=True)
        opp_kings_c = opp_kings.sum(dim=1, keepdim=True)

        mat_diff = ((my_men_c + 1.5 * my_kings_c) - (opp_men_c + 1.5 * opp_kings_c)) / 12.0
        my_back = (canonical_boards[:, 28:32] > 0).float().sum(dim=1, keepdim=True) / 4.0
        opp_back = (canonical_boards[:, 0:4] < 0).float().sum(dim=1, keepdim=True) / 4.0
        phase = (my_men_c + my_kings_c + opp_men_c + opp_kings_c) / 24.0

        return torch.cat(
            [
                my_men,
                my_kings,
                opp_men,
                opp_kings,
                my_men_c / 12.0,
                my_kings_c / 12.0,
                opp_men_c / 12.0,
                opp_kings_c / 12.0,
                mat_diff,
                my_back,
                opp_back,
                phase,
            ],
            dim=1,
        )

    @torch.inference_mode()
    def heuristic_eval(self, canonical_boards: torch.Tensor) -> torch.Tensor:
        """Vectorized heuristic matching heuristicEvaluateCanonical() in TypeScript."""
        my_men = (canonical_boards == 1).float()
        my_kings = (canonical_boards == 2).float()
        opp_men = (canonical_boards == -1).float()
        opp_kings = (canonical_boards == -2).float()

        my_score = (
            my_men * (1.0 + self.my_adv + 0.1 * self.is_center + 0.12 * self.my_back)
            + my_kings * (1.65 + 0.1 * self.is_center + 0.05 * self.my_back)
        ).sum(dim=1)
        opp_score = (
            opp_men * (1.0 + self.opp_adv + 0.1 * self.is_center + 0.12 * self.opp_back)
            + opp_kings * (1.65 + 0.1 * self.is_center + 0.05 * self.opp_back)
        ).sum(dim=1)

        return torch.tanh((my_score - opp_score) / 4.0)

    @torch.inference_mode()
    def material_diff(self, canonical_boards: torch.Tensor) -> torch.Tensor:
        """Current player material minus opponent material (men=1.0, kings=1.5)."""
        my_mat = (canonical_boards == 1).float().sum(dim=1) + 1.5 * (canonical_boards == 2).float().sum(dim=1)
        opp_mat = (canonical_boards == -1).float().sum(dim=1) + 1.5 * (canonical_boards == -2).float().sum(dim=1)
        return my_mat - opp_mat

    @torch.inference_mode()
    def random_openings(self, count: int, plies: int = 2) -> torch.Tensor:
        """Generate `count` starting canonical boards after `plies` random legal plies."""
        boards = self.initial_boards(count)
        for _ in range(plies):
            cand_g, cand_next, _, _ = self.generate_moves(boards)
            if cand_g.numel() == 0:
                break
            rand_scores = torch.rand(cand_g.shape[0], device=self.device)
            chosen_idx = segmented_argmax(cand_g, rand_scores, count)
            valid = chosen_idx >= 0
            if valid.any():
                boards = boards.clone()
                boards[valid] = cand_next[chosen_idx[valid]]
        return boards


def segmented_argmax(group_idx: torch.Tensor, scores: torch.Tensor, num_groups: int) -> torch.Tensor:
    """Return index into `scores` of the maximum element per group [0..num_groups-1], or -1 if empty.

    Uses a pure tensor scatter/sort pattern that works reliably across CUDA, MPS, and CPU.
    """
    device = scores.device
    out = torch.full((num_groups,), -1, dtype=torch.long, device=device)
    if group_idx.numel() == 0:
        return out

    # Use float32 scores on MPS (which may lack float64 scatter_reduce)
    s = scores.float()
    max_per_group = torch.full((num_groups,), -1e30, dtype=torch.float32, device=device)
    max_per_group.scatter_reduce_(0, group_idx, s, reduce="amax", include_self=True)

    is_max = s >= (max_per_group[group_idx] - 1e-12)
    cand_positions = torch.arange(group_idx.numel(), dtype=torch.long, device=device)
    masked_pos = torch.where(is_max, cand_positions, torch.full_like(cand_positions, -1))
    out.scatter_reduce_(0, group_idx, masked_pos, reduce="amax", include_self=True)
    return out


def _explore_jumps_py(
    board: list[int],
    curr_sq: int,
    piece: int,
    path: list[int],
    captured: list[int],
    out: list[tuple[list[int], list[int], bool, bool, list[int]]],
    was_man: bool,
    step_table: list[list[int]],
    mid_table: list[list[int]],
    dst_table: list[list[int]],
) -> None:
    max_dirs = 4 if piece == 2 else 2
    found = False
    for d in range(max_dirs):
        mid = mid_table[curr_sq][d]
        dst = dst_table[curr_sq][d]
        if mid < 0 or dst < 0:
            continue
        mid_val = board[mid]
        if mid_val in (-1, -2) and board[dst] == 0:
            found = True
            board[curr_sq] = 0
            board[mid] = -3
            promoted = piece == 1 and dst < 4
            new_piece = 2 if promoted else piece
            board[dst] = new_piece
            path.append(dst)
            captured.append(mid)

            if promoted:
                fin = [0 if x == -3 else x for x in board]
                next_canon = [-fin[31 - i] for i in range(32)]
                out.append((path.copy(), captured.copy(), True, was_man, next_canon))
            else:
                _explore_jumps_py(
                    board, dst, new_piece, path, captured, out, was_man, step_table, mid_table, dst_table
                )

            path.pop()
            captured.pop()
            board[dst] = 0
            board[mid] = mid_val
            board[curr_sq] = piece

    if not found and captured:
        fin = [0 if x == -3 else x for x in board]
        next_canon = [-fin[31 - i] for i in range(32)]
        out.append((path.copy(), captured.copy(), False, was_man, next_canon))


def _build_py_tables() -> tuple[list[list[int]], list[list[int]], list[list[int]]]:
    step_t: list[list[int]] = []
    mid_t: list[list[int]] = []
    dst_t: list[list[int]] = []
    for sq in range(32):
        r, c = sq_to_row_col(sq)
        s_row, m_row, d_row = [-1] * 4, [-1] * 4, [-1] * 4
        for d in range(4):
            nr, nc = r + DR[d], c + DC[d]
            if 0 <= nr < 8 and 0 <= nc < 8:
                s_row[d] = nr * 4 + (nc >> 1)
            jr, jc = r + 2 * DR[d], c + 2 * DC[d]
            if 0 <= jr < 8 and 0 <= jc < 8:
                m_row[d] = nr * 4 + (nc >> 1)
                d_row[d] = jr * 4 + (jc >> 1)
        step_t.append(s_row)
        mid_t.append(m_row)
        dst_t.append(d_row)
    return step_t, mid_t, dst_t


_PY_STEP, _PY_MID, _PY_DST = _build_py_tables()


def legal_moves_canonical_py(
    canonical: list[int],
) -> list[tuple[list[int], list[int], bool, bool, list[int]]]:
    """Return list of (path, captured, is_promotion, is_man_move, next_canonical)."""
    board = canonical.copy()
    jumps: list[tuple[list[int], list[int], bool, bool, list[int]]] = []
    for sq in range(32):
        p = board[sq]
        if p in (1, 2):
            _explore_jumps_py(
                board, sq, p, [sq], [], jumps, p == 1, _PY_STEP, _PY_MID, _PY_DST
            )
    if jumps:
        return jumps

    steps: list[tuple[list[int], list[int], bool, bool, list[int]]] = []
    for sq in range(32):
        p = board[sq]
        if p not in (1, 2):
            continue
        max_dirs = 4 if p == 2 else 2
        for d in range(max_dirs):
            dst = _PY_STEP[sq][d]
            if dst < 0 or board[dst] != 0:
                continue
            promo = p == 1 and dst < 4
            after = board.copy()
            after[sq] = 0
            after[dst] = 2 if promo else p
            next_canon = [-after[31 - i] for i in range(32)]
            steps.append(([sq, dst], [], promo, p == 1, next_canon))
    return steps


def from_canonical_py(canonical: list[int], turn: str) -> list[int]:
    if turn == "black":
        return canonical.copy()
    return [-canonical[31 - i] for i in range(32)]


@torch.inference_mode()
def play_showcase_game(
    env: VectorizedCheckersEnv,
    eval_black: Callable[[torch.Tensor], torch.Tensor],
    eval_white: Callable[[torch.Tensor], torch.Tensor],
    black_name: str,
    white_name: str,
    max_plies: int = 120,
    seed: Optional[int] = None,
) -> dict:
    """Record a single showcase match in real-board orientation matching ShowcaseGame TS type."""
    gen = torch.Generator(device="cpu")
    if seed is not None:
        gen.manual_seed(seed)

    canonical = [-1] * 12 + [0] * 8 + [1] * 12
    turn = "black"
    no_progress = 0

    init_t = torch.tensor([canonical], dtype=torch.int8, device=env.device)
    init_eval = float(eval_black(init_t)[0].item())

    frames: list[dict] = [
        {
            "board": from_canonical_py(canonical, turn),
            "turn": turn,
            "from": None,
            "to": None,
            "captured": [],
            "evalScore": round(init_eval, 4),
        }
    ]

    winner = "draw"
    win_reason = "Move limit reached"

    for _ in range(max_plies):
        moves = legal_moves_canonical_py(canonical)
        if not moves:
            winner = "white" if turn == "black" else "black"
            win_reason = f"{'Black' if turn == 'black' else 'White'} has no legal moves"
            break

        if len(moves) == 1:
            chosen = moves[0]
        else:
            next_batch = torch.tensor([m[4] for m in moves], dtype=torch.int8, device=env.device)
            active_eval = eval_black if turn == "black" else eval_white
            scores = -active_eval(next_batch).cpu()
            # tiny jitter for variety
            scores = scores + (torch.rand(len(moves), generator=gen) - 0.5) * 1e-3
            best_i = int(torch.argmax(scores).item())
            chosen = moves[best_i]

        path, captured, _is_promo, is_man_move, next_canon = chosen
        map_sq = (lambda s: s) if turn == "black" else rotate180
        real_path = [map_sq(s) for s in path]
        real_cap = [map_sq(s) for s in captured]

        no_progress = 0 if (captured or is_man_move) else no_progress + 1
        canonical = next_canon
        turn = "white" if turn == "black" else "black"

        bt = torch.tensor([canonical], dtype=torch.int8, device=env.device)
        e_side = float(eval_black(bt)[0].item())
        e_black = e_side if turn == "black" else -e_side

        frames.append(
            {
                "board": from_canonical_py(canonical, turn),
                "turn": turn,
                "from": real_path[0],
                "to": real_path[-1],
                "captured": real_cap,
                "evalScore": round(e_black, 4),
                "label": format_pdn_move(real_path, bool(real_cap)),
            }
        )

        opp_has_piece = any(v > 0 for v in canonical)
        if not opp_has_piece:
            winner = "white" if turn == "black" else "black"
            win_reason = "Captured all enemy pieces"
            break
        if no_progress >= 80:
            winner = "draw"
            win_reason = "40-move rule"
            break

    return {
        "blackName": black_name,
        "whiteName": white_name,
        "winner": winner,
        "winReason": win_reason,
        "frames": frames,
    }
