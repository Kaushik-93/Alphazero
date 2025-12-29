import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class TicTacToe:
    def __init__(self):
        self.wins = [
            [0,1,2],[3,4,5],[6,7,8],
            [0,3,6],[1,4,7],[2,5,8],
            [0,4,8],[2,4,6]
        ]

    def get_valid_moves(self, board):
        return [i for i in range(9) if board[i] == 0]

    def play(self, board, move):
        new_board = board.copy()
        new_board[move] = 1
        return -new_board   # switch perspective

    def check_game_over(self, board):
        for w in self.wins:
            s = board[w[0]] + board[w[1]] + board[w[2]]
            if s == 3: return 1
            if s == -3: return -1
        return None

class AlphaZeroNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(9, 64)
        self.fc2 = nn.Linear(64, 64)
        self.policy = nn.Linear(64, 9)
        self.value = nn.Linear(64, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        policy = F.softmax(self.policy(x), dim=1)
        value = torch.tanh(self.value(x))
        return policy, value

class Node:
    def __init__(self, prior):
        self.P = prior
        self.N = 0
        self.W = 0
        self.Q = 0
        self.children = {}

    def expand(self, policy, valid_moves):
        for a in valid_moves:
            self.children[a] = Node(policy[a])

    def select(self, c_puct=1.0):
        best_score = -1e9
        best_action = None
        best_child = None

        for a, child in self.children.items():
            u = child.Q + c_puct * child.P * np.sqrt(self.N + 1) / (1 + child.N)
            if u > best_score:
                best_score = u
                best_action = a
                best_child = child

        return best_action, best_child

    def update(self, value):
        self.N += 1
        self.W += value
        self.Q = self.W / self.N

class MCTS:
    def __init__(self, model, game, simulations=50):
        self.model = model
        self.game = game
        self.simulations = simulations

    def search(self, board):
        root = Node(1)

        policy, _ = self.model(torch.tensor(board).float().unsqueeze(0))
        policy = policy.detach().numpy()[0]
        root.expand(policy, self.game.get_valid_moves(board))

        for _ in range(self.simulations):
            node = root
            state = board.copy()
            path = [node]

            # Selection
            while node.children:
                action, node = node.select()
                state = self.game.play(state, action)
                path.append(node)

            # Evaluation
            result = self.game.check_game_over(state)
            if result is None:
                policy, value = self.model(torch.tensor(state).float().unsqueeze(0))
                policy = policy.detach().numpy()[0]
                value = value.item()
                node.expand(policy, self.game.get_valid_moves(state))
            else:
                value = result

            # Backpropagation
            for n in reversed(path):
                n.update(value)
                value = -value

        pi = np.zeros(9)
        for a, child in root.children.items():
            pi[a] = child.N

        s = np.sum(pi)
        # guard against division by zero or NaNs
        if not np.isfinite(s) or s <= 0:
            # fallback: uniform over available child moves
            if root.children:
                pi = np.zeros(9)
                for a in root.children.keys():
                    pi[a] = 1.0
                s = np.sum(pi)
            else:
                # no children (shouldn't normally happen) -> uniform over all moves
                pi = np.ones(9)
                s = 9.0

        return pi / s


def self_play(model, game, mcts):
    board = np.zeros(9)
    memory = []

    while True:
        pi = mcts.search(board)
        memory.append((board.copy(), pi))

        move = np.random.choice(9, p=pi)
        board = game.play(board, move)

        result = game.check_game_over(board)
        if result is not None:
            data = []
            for state, pi in memory:
                data.append((state, pi, result))
                result = -result
            return data

def train(model, optimizer, data, epochs=10):
    """Train the model on `data` for `epochs` epochs.

    Returns:
        float: average loss over all updates performed (useful for tracking training progress).
    """
    losses = []
    for _ in range(epochs):
        for state, pi, z in data:
            state = torch.tensor(state).float().unsqueeze(0)
            pi = torch.tensor(pi).float().unsqueeze(0)
            z = torch.tensor([z]).float()

            pred_pi, pred_z = model(state)

            loss = F.mse_loss(pred_z.squeeze(), z) \
                 - torch.sum(pi * torch.log(pred_pi + 1e-8))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # record loss scalar for monitoring
            try:
                losses.append(loss.item())
            except Exception:
                # if loss is a tensor with grad, convert safely
                losses.append(float(loss.detach().cpu().numpy()))

    if len(losses) == 0:
        return 0.0
    return float(np.mean(losses))
