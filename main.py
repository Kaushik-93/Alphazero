from utils import TicTacToe, AlphaZeroNet, self_play, train, MCTS
import torch
from plot_utils import plot_training

game = TicTacToe()
model = AlphaZeroNet()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

history = {"iteration": [], "train_loss": []}

for iteration in range(30):
    mcts = MCTS(model, game)
    data = []

    for _ in range(20):
        data += self_play(model, game, mcts)

    avg_loss = train(model, optimizer, data)
    history["iteration"].append(iteration)
    history["train_loss"].append(avg_loss)

    print(f"Iteration {iteration} complete — avg_loss={avg_loss:.4f}")

# After training, write a simple plot of training loss
saved = plot_training(history, save_path="training.png", show=False)
if saved:
    print(f"Saved training plot to: {saved}")
