#!/usr/bin/env python3
"""
AutoDAIdact v2 - Enhanced Main Entry Point with all features

Comprehensive CLI for AutoDAIdact's full autodidactic AI capabilities.
"""

import sys
import os

# Add autodaidact to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'autodaidact'))

print("🚀 Loading AutoDAIdact modules...")

def print_banner():
    """Display the AutoDAIdact banner."""
    banner = """
    ╔══════════════════════════════════════════════════════════╗
    ║                                                          ║
    ║              A U T O D A I D A C T   v2.0                ║
    ║                                                          ║
    ║        Autodidactic Artificial Intelligence              ║
    ║                                                          ║
    ║   RL • Ensemble • Meta-Learning • LLM • Multi-Agent      ║
    ║                                                          ║
    ╚══════════════════════════════════════════════════════════╝
    """
    print(banner)


def main_menu():
    """Display enhanced main menu."""
    while True:
        print("\n" + "="*70)
        print("AUTODAIDACT - MAIN MENU")
        print("="*70)
        print("\n📚 BASIC DEMOS:")
        print("  1. Run CartPole Environment")
        print("  2. Test Classification Agent (DistilBERT)")
        print("  3. Test Translation Agent (Opus-MT)")
        print("\n🤖 ADVANCED RL ALGORITHMS:")
        print("  4. Train DQN Agent (Deep Q-Network)")
        print("  5. Train PPO Agent (Proximal Policy Optimization)")
        print("  6. Train A3C Agent (Async Advantage Actor-Critic)")
        print("  7. Train SAC Agent (Soft Actor-Critic - Continuous)")
        print("\n🧠 AUTODIDACTIC FEATURES:")
        print("  8. Curriculum Learning Demo")
        print("  9. Self-Improvement Loop")
        print(" 10. Meta-Learning (MAML) Demo")
        print("\n🤝 ENSEMBLE LEARNING:")
        print(" 11. Voting Ensemble Demo")
        print(" 12. Stacking Ensemble Demo")
        print("\n💬 LLM INTEGRATION:")
        print(" 13. LLM-Guided RL Agent")
        print(" 14. LLM Exploration Guide")
        print("\n🌍 CUSTOM ENVIRONMENTS:")
        print(" 15. GridWorld Demo")
        print(" 16. TextWorld Demo")
        print("\n👥 MULTI-AGENT:")
        print(" 17. Competitive Agents Demo")
        print("\n🔧 SYSTEM:")
        print(" 18. View System Info")
        print("  0. Exit")
        print("="*70)

        choice = input("\n👉 Enter your choice: ").strip()

        try:
            if choice == '0':
                print("\n✨ Goodbye! Keep learning!\n")
                break
            elif choice == '1':
                run_cartpole_demo()
            elif choice == '2':
                test_classification()
            elif choice == '3':
                test_translation()
            elif choice == '4':
                train_agent_quick("dqn")
            elif choice == '5':
                train_agent_quick("ppo")
            elif choice == '6':
                train_agent_quick("a3c")
            elif choice == '7':
                train_agent_quick("sac")
            elif choice == '8':
                curriculum_demo()
            elif choice == '9':
                self_improvement_demo()
            elif choice == '10':
                meta_learning_demo()
            elif choice == '11':
                ensemble_voting_demo()
            elif choice == '12':
                ensemble_stacking_demo()
            elif choice == '13':
                llm_guided_demo()
            elif choice == '14':
                llm_exploration_demo()
            elif choice == '15':
                gridworld_demo()
            elif choice == '16':
                textworld_demo()
            elif choice == '17':
                multiagent_demo()
            elif choice == '18':
                show_system_info()
            else:
                print("\n❌ Invalid choice. Please try again.")
        except KeyboardInterrupt:
            print("\n\n⚠️  Operation cancelled by user.")
        except Exception as e:
            print(f"\n❌ Error: {e}")
            import traceback
            traceback.print_exc()


def run_cartpole_demo():
    """Run CartPole environment demo."""
    print("\n" + "-"*70)
    print("📊 CartPole Environment Demo")
    print("-"*70)

    try:
        import gym
        from autodaidact.autolearn.agents.dqn_agent import DQNAgent

        env = gym.make('CartPole-v1')
        agent = DQNAgent(state_size=4, action_size=2)

        print("\n🎮 Running 5 episodes with random DQN agent...")

        for ep in range(5):
            state = env.reset()
            episode_reward = 0
            done = False
            steps = 0

            while not done and steps < 500:
                action = agent.select_action(state, training=True)
                next_state, reward, done, _ = env.step(action)
                agent.learn(state, action, reward, next_state, done)

                episode_reward += reward
                state = next_state
                steps += 1

            print(f"  Episode {ep+1}: Reward = {episode_reward:.1f}, Steps = {steps}")

        env.close()
        print("\n✅ Demo complete!")

    except Exception as e:
        print(f"\n❌ Error: {e}")


def train_agent_quick(agent_type="dqn"):
    """Quick training demo for different agents."""
    print(f"\n🚀 Quick Training: {agent_type.upper()}")
    print(f"Training for 50 episodes on CartPole...")

    try:
        import gym
        import numpy as np

        env = gym.make('CartPole-v1')

        if agent_type == "dqn":
            from autodaidact.autolearn.agents.dqn_agent import DQNAgent
            agent = DQNAgent(state_size=4, action_size=2)
        elif agent_type == "ppo":
            from autodaidact.autolearn.agents.ppo_agent import PPOAgent
            agent = PPOAgent(state_size=4, action_size=2)
        elif agent_type == "a3c":
            from autodaidact.autolearn.agents.a3c_agent import A3CAgent
            agent = A3CAgent(state_size=4, action_size=2)
        elif agent_type == "sac":
            print("⚠️  SAC requires continuous actions. Using DQN instead.")
            from autodaidact.autolearn.agents.dqn_agent import DQNAgent
            agent = DQNAgent(state_size=4, action_size=2)
        else:
            print(f"❌ Unknown agent type: {agent_type}")
            return

        rewards = []
        for ep in range(50):
            state = env.reset()
            episode_reward = 0
            done = False

            while not done:
                action = agent.select_action(state, training=True)
                next_state, reward, done, _ = env.step(action)
                agent.learn(state, action, reward, next_state, done)
                episode_reward += reward
                state = next_state

            rewards.append(episode_reward)

            if ep % 10 == 0:
                avg = np.mean(rewards[-10:]) if len(rewards) >= 10 else np.mean(rewards)
                print(f"  Episode {ep}: Avg Reward = {avg:.1f}")

        env.close()
        print(f"\n✅ Final Average: {np.mean(rewards[-10:]):.1f}")

    except Exception as e:
        print(f"❌ Error: {e}")


def curriculum_demo():
    """Demonstrate curriculum learning."""
    print("\n📚 Curriculum Learning Demo")
    print("This demonstrates progressive difficulty increase...")

    try:
        from autodaidact.autolearn.autodidactic.curriculum_learning import ThresholdScheduler, CurriculumEnvironment
        import gym

        env = gym.make('CartPole-v1')

        # Define curriculum levels (simplified)
        difficulty_params = [
            {"description": "Easy - Standard CartPole"},
            {"description": "Medium - Harder CartPole"},
            {"description": "Hard - Expert CartPole"},
        ]

        scheduler = ThresholdScheduler(thresholds=[150, 300, 450])
        curriculum_env = CurriculumEnvironment(env, scheduler, difficulty_params)

        print("\n🎯 Starting curriculum training...")
        print(f"Level {scheduler.get_current_level()}: {difficulty_params[0]['description']}")

        # Simulate training
        for ep in range(30):
            state = curriculum_env.reset()
            episode_reward = 0
            done = False

            while not done:
                action = env.action_space.sample()  # Random policy
                next_state, reward, done, _ = curriculum_env.step(action)
                episode_reward += reward
                state = next_state

            # Check for curriculum advancement
            advanced = curriculum_env.update_curriculum(episode_reward)

            if ep % 10 == 0:
                print(f"  Episode {ep}: Reward = {episode_reward:.1f}, Level = {scheduler.get_current_level()}")

        curriculum_env.close()
        print("\n✅ Curriculum demo complete!")

    except Exception as e:
        print(f"❌ Error: {e}")


def self_improvement_demo():
    """Demonstrate self-improvement loop."""
    print("\n🧠 Self-Improvement Loop Demo")
    print("Agent identifies weaknesses and focuses training...")

    try:
        import gym
        from autodaidact.autolearn.agents.dqn_agent import DQNAgent
        from autodaidact.autolearn.autodidactic.self_improvement import SelfImprovementLoop

        env = gym.make('CartPole-v1')
        agent = DQNAgent(state_size=4, action_size=2)

        improvement_loop = SelfImprovementLoop(agent, env, improvement_threshold=0.8)

        print("\n🔍 Identifying weaknesses...")
        weak_states = improvement_loop.identify_weaknesses(n_episodes=20)
        print(f"Found {len(weak_states)} potential weak states")

        print("\n🎯 Generating improvement goals...")
        goals = improvement_loop.generate_goals(n_goals=5)
        print(f"Generated {len(goals)} goals for improvement")

        print("\n💪 Focused training...")
        stats = improvement_loop.focused_training(n_episodes=30, focus_ratio=0.7)
        print(f"Completed {stats['weak_state_episodes']} episodes focused on weak states")

        env.close()
        print("\n✅ Self-improvement demo complete!")

    except Exception as e:
        print(f"❌ Error: {e}")


def ensemble_voting_demo():
    """Demonstrate ensemble voting."""
    print("\n🤝 Ensemble Voting Demo")

    try:
        import gym
        from autodaidact.autolearn.agents.dqn_agent import DQNAgent
        from autodaidact.autolearn.ensemble.ensemble_agent import VotingEnsemble

        env = gym.make('CartPole-v1')

        # Create ensemble of 3 agents
        agents = [DQNAgent(state_size=4, action_size=2) for _ in range(3)]
        ensemble = VotingEnsemble(agents, weighted=False)

        print("\n🗳️  Running ensemble with majority voting...")

        for ep in range(10):
            state = env.reset()
            episode_reward = 0
            done = False

            while not done:
                action = ensemble.select_action(state, training=True)
                next_state, reward, done, _ = env.step(action)
                ensemble.learn(state, action, reward, next_state, done)
                episode_reward += reward
                state = next_state

            print(f"  Episode {ep+1}: Reward = {episode_reward:.1f}")

        env.close()
        print("\n✅ Ensemble demo complete!")

    except Exception as e:
        print(f"❌ Error: {e}")


def gridworld_demo():
    """Demonstrate GridWorld environment."""
    print("\n🌍 GridWorld Demo")

    try:
        from autodaidact.autolearn.envs.custom.gridworld import GridWorld

        env = GridWorld(grid_size=5, n_obstacles=3)

        print("\n🎮 Running 3 episodes in GridWorld...")

        for ep in range(3):
            state = env.reset()
            print(f"\nEpisode {ep+1}:")
            env.render()

            done = False
            steps = 0

            while not done and steps < 20:
                action = env.action_space.sample()
                next_state, reward, done, info = env.step(action)
                steps += 1

                if done:
                    print(f"\n✅ Reached goal in {steps} steps!")
                    env.render()

        env.close()
        print("\n✅ GridWorld demo complete!")

    except Exception as e:
        print(f"❌ Error: {e}")


def llm_guided_demo():
    """Demonstrate LLM-guided RL."""
    print("\n💬 LLM-Guided RL Demo")
    print("⚠️  Note: This requires downloading language models (may be slow)")

    response = input("Continue? (y/n): ").strip().lower()
    if response != 'y':
        return

    try:
        import gym
        from autodaidact.autolearn.agents.dqn_agent import DQNAgent
        from autodaidact.autolearn.llm_integration.llm_rl_agent import LLMGuidedAgent

        env = gym.make('CartPole-v1')
        base_agent = DQNAgent(state_size=4, action_size=2)

        print("\n📥 Loading LLM (this may take a moment)...")
        llm_agent = LLMGuidedAgent(base_agent, llm_model_name="gpt2", use_llm_prob=0.3)

        print("\n🤖 Running LLM-guided agent...")

        for ep in range(5):
            state = env.reset()
            episode_reward = 0
            done = False

            while not done:
                action = llm_agent.select_action(state, training=True)
                next_state, reward, done, _ = env.step(action)
                llm_agent.learn(state, action, reward, next_state, done)
                episode_reward += reward
                state = next_state

            print(f"  Episode {ep+1}: Reward = {episode_reward:.1f}")

        env.close()
        print("\n✅ LLM-guided demo complete!")

    except Exception as e:
        print(f"❌ Error: {e}")


def multiagent_demo():
    """Demonstrate multi-agent competition."""
    print("\n👥 Multi-Agent Demo")

    try:
        import gym
        from autodaidact.autolearn.agents.dqn_agent import DQNAgent
        from autodaidact.autolearn.multiagent.marl import CompetitiveScenario, MultiAgentEnvironment

        env = gym.make('CartPole-v1')

        # Create 2 competing agents
        agents = [DQNAgent(state_size=4, action_size=2) for _ in range(2)]
        scenario = CompetitiveScenario(agents)
        ma_env = MultiAgentEnvironment(env, n_agents=2)

        print("\n⚔️  Running competitive scenario (5 episodes)...")

        for ep in range(5):
            results = scenario.run_episode(ma_env, max_steps=200)
            print(f"  Episode {ep+1}: Winner = Agent {results['winner']+1}, Scores = {results['scores']}")

        env.close()
        print("\n✅ Multi-agent demo complete!")

    except Exception as e:
        print(f"❌ Error: {e}")


def show_system_info():
    """Display system information."""
    print("\n" + "-"*70)
    print("💻 System Information")
    print("-"*70)

    try:
        import torch
        print(f"PyTorch: {torch.__version__}")
        print(f"CUDA Available: {torch.cuda.is_available()}")
    except:
        print("PyTorch: Not installed")

    try:
        import transformers
        print(f"Transformers: {transformers.__version__}")
    except:
        print("Transformers: Not installed")

    try:
        import gym
        print(f"Gym: {gym.__version__}")
    except:
        print("Gym: Not installed")

    print(f"\nPython: {sys.version}")
    print("-"*70)


# Simplified stubs for other functions
def test_classification():
    print("\n⚠️  Classification agent demo - requires transformers library")
    print("Install: pip install transformers")

def test_translation():
    print("\n⚠️  Translation agent demo - requires transformers library")
    print("Install: pip install transformers")

def meta_learning_demo():
    print("\n⚠️  Meta-learning demo requires multiple tasks - see examples/")

def ensemble_stacking_demo():
    print("\n⚠️  Stacking ensemble demo - see examples/ensemble_stacking.py")

def llm_exploration_demo():
    print("\n⚠️  LLM exploration demo - requires language models")

def textworld_demo():
    print("\n⚠️  TextWorld demo - see autodaidact/autolearn/envs/custom/gridworld.py")


if __name__ == "__main__":
    try:
        print_banner()
        print("\n✨ Welcome to AutoDAIdact v2.0!")
        print("A comprehensive autodidactic AI system\n")
        main_menu()
    except KeyboardInterrupt:
        print("\n\n👋 Interrupted by user. Goodbye!\n")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
