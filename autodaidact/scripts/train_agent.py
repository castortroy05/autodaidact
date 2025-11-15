#!/usr/bin/env python3
"""
Training Script for RL Agents

This script trains reinforcement learning agents on various environments
and tracks their performance.
"""

import sys
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import gym
from autodaidact.autolearn.agents.dqn_agent import DQNAgent


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train RL agents")

    parser.add_argument(
        "--env", type=str, default="CartPole-v1", help="Gym environment name"
    )
    parser.add_argument(
        "--agent", type=str, default="dqn", choices=["dqn"], help="Agent type"
    )
    parser.add_argument(
        "--episodes", type=int, default=500, help="Number of training episodes"
    )
    parser.add_argument(
        "--max-steps", type=int, default=500, help="Maximum steps per episode"
    )
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument(
        "--epsilon-start", type=float, default=1.0, help="Initial epsilon"
    )
    parser.add_argument("--epsilon-end", type=float, default=0.01, help="Final epsilon")
    parser.add_argument(
        "--epsilon-decay", type=float, default=0.995, help="Epsilon decay rate"
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size")
    parser.add_argument(
        "--buffer-size", type=int, default=10000, help="Replay buffer size"
    )
    parser.add_argument(
        "--target-update-freq",
        type=int,
        default=10,
        help="Target network update frequency",
    )
    parser.add_argument(
        "--save-freq", type=int, default=50, help="Model save frequency"
    )
    parser.add_argument(
        "--save-dir", type=str, default="./models", help="Directory to save models"
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--render", action="store_true", help="Render environment during training"
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Print detailed training info"
    )

    return parser.parse_args()


def create_agent(args, state_size, action_size):
    """Create an agent based on arguments."""
    if args.agent == "dqn":
        return DQNAgent(
            state_size=state_size,
            action_size=action_size,
            learning_rate=args.lr,
            gamma=args.gamma,
            epsilon_start=args.epsilon_start,
            epsilon_end=args.epsilon_end,
            epsilon_decay=args.epsilon_decay,
            buffer_size=args.buffer_size,
            batch_size=args.batch_size,
            target_update_freq=args.target_update_freq,
        )
    else:
        raise ValueError(f"Unknown agent type: {args.agent}")


def train(args):
    """Main training loop."""
    # Set random seeds
    np.random.seed(args.seed)

    # Create environment
    env = gym.make(args.env)
    env.seed(args.seed)

    state_size = env.observation_space.shape[0]
    action_size = env.action_space.n

    print(f"\n{'='*60}")
    print(f"Training {args.agent.upper()} on {args.env}")
    print(f"{'='*60}")
    print(f"State size: {state_size}")
    print(f"Action size: {action_size}")
    print(f"Episodes: {args.episodes}")
    print(f"Max steps per episode: {args.max_steps}")
    print(f"{'='*60}\n")

    # Create agent
    agent = create_agent(args, state_size, action_size)

    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)

    # Training metrics
    episode_rewards = []
    episode_lengths = []
    moving_avg_rewards = []
    best_avg_reward = -float("inf")

    # Training loop
    for episode in range(args.episodes):
        state = env.reset()
        episode_reward = 0
        episode_length = 0

        for step in range(args.max_steps):
            if args.render:
                env.render()

            # Select and perform action
            action = agent.select_action(state, training=True)
            next_state, reward, done, _ = env.step(action)

            # Store experience and learn
            agent.learn(state, action, reward, next_state, done)

            episode_reward += reward
            episode_length += 1
            state = next_state

            if done:
                break

        # Record metrics
        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)

        # Calculate moving average (last 100 episodes)
        if len(episode_rewards) >= 100:
            moving_avg = np.mean(episode_rewards[-100:])
        else:
            moving_avg = np.mean(episode_rewards)
        moving_avg_rewards.append(moving_avg)

        # Print progress
        if (episode + 1) % 10 == 0 or args.verbose:
            stats = agent.get_stats()
            print(
                f"Episode {episode + 1}/{args.episodes} | "
                f"Reward: {episode_reward:.2f} | "
                f"Avg(100): {moving_avg:.2f} | "
                f"Epsilon: {stats['epsilon']:.3f} | "
                f"Loss: {stats['avg_loss']:.4f}"
            )

        # Save best model
        if moving_avg > best_avg_reward and len(episode_rewards) >= 100:
            best_avg_reward = moving_avg
            model_path = os.path.join(args.save_dir, f"{args.agent}_best.pth")
            agent.save(model_path)
            if args.verbose:
                print(f"  ’ New best avg reward: {best_avg_reward:.2f} (model saved)")

        # Periodic save
        if (episode + 1) % args.save_freq == 0:
            model_path = os.path.join(
                args.save_dir, f"{args.agent}_episode_{episode + 1}.pth"
            )
            agent.save(model_path)
            if args.verbose:
                print(f"  ’ Model saved: {model_path}")

    # Final save
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    final_model_path = os.path.join(args.save_dir, f"{args.agent}_final_{timestamp}.pth")
    agent.save(final_model_path)

    print(f"\n{'='*60}")
    print("Training Complete!")
    print(f"{'='*60}")
    print(f"Final average reward (last 100 episodes): {moving_avg:.2f}")
    print(f"Best average reward: {best_avg_reward:.2f}")
    print(f"Final model saved: {final_model_path}")
    print(f"{'='*60}\n")

    # Close environment
    env.close()

    # Plot training curves
    plot_results(episode_rewards, moving_avg_rewards, args)

    return agent, episode_rewards, moving_avg_rewards


def plot_results(episode_rewards, moving_avg_rewards, args):
    """Plot training results."""
    try:
        plt.figure(figsize=(12, 5))

        # Plot episode rewards
        plt.subplot(1, 2, 1)
        plt.plot(episode_rewards, alpha=0.6, label="Episode Reward")
        plt.plot(moving_avg_rewards, linewidth=2, label="Moving Average (100 episodes)")
        plt.xlabel("Episode")
        plt.ylabel("Reward")
        plt.title(f"Training Progress: {args.agent.upper()} on {args.env}")
        plt.legend()
        plt.grid(True, alpha=0.3)

        # Plot moving average only
        plt.subplot(1, 2, 2)
        plt.plot(moving_avg_rewards, linewidth=2, color="orange")
        plt.xlabel("Episode")
        plt.ylabel("Average Reward (100 episodes)")
        plt.title("Moving Average Reward")
        plt.grid(True, alpha=0.3)

        plt.tight_layout()

        # Save plot
        plot_path = os.path.join(
            args.save_dir, f"{args.agent}_{args.env}_training_curve.png"
        )
        plt.savefig(plot_path, dpi=150)
        print(f"Training curve saved: {plot_path}")

        # Try to display (may not work in headless mode)
        try:
            plt.show()
        except:
            pass

    except Exception as e:
        print(f"Warning: Could not plot results: {e}")


def evaluate_agent(agent, env_name, num_episodes=10, render=False):
    """Evaluate a trained agent."""
    env = gym.make(env_name)
    rewards = []

    print(f"\nEvaluating agent for {num_episodes} episodes...")

    for episode in range(num_episodes):
        state = env.reset()
        episode_reward = 0
        done = False

        while not done:
            if render:
                env.render()

            action = agent.select_action(state, training=False)
            state, reward, done, _ = env.step(action)
            episode_reward += reward

        rewards.append(episode_reward)
        print(f"Episode {episode + 1}: Reward = {episode_reward}")

    env.close()

    avg_reward = np.mean(rewards)
    std_reward = np.std(rewards)

    print(f"\nEvaluation Results:")
    print(f"Average Reward: {avg_reward:.2f} ± {std_reward:.2f}")
    print(f"Min Reward: {min(rewards):.2f}")
    print(f"Max Reward: {max(rewards):.2f}")

    return rewards


if __name__ == "__main__":
    try:
        args = parse_args()
        agent, rewards, moving_avg = train(args)

        # Optional: Evaluate the trained agent
        print("\nWould you like to evaluate the trained agent? (y/n)")
        # For automated runs, skip this
        # choice = input().strip().lower()
        # if choice == 'y':
        #     evaluate_agent(agent, args.env, num_episodes=10, render=args.render)

    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")
        sys.exit(0)
    except Exception as e:
        print(f"\nError during training: {e}")
        import traceback

        traceback.print_exc()
        sys.exit(1)
