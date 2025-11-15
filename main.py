#!/usr/bin/env python3
"""
AutoDAIdact - Main Entry Point

This script provides a CLI interface to interact with various components
of the AutoDAIdact system, including RL environments, LLM agents, and training.
"""

import sys
import os

# Add autodaidact to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'autodaidact'))

from autodaidact.autolearn.envs.autolearn_env import AutoLearnEnv


def print_banner():
    """Display the AutoDAIdact banner."""
    banner = """
    TPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPW
    Q                                                          Q
    Q              A U T O D A I D A C T                       Q
    Q                                                          Q
    Q        Autodidactic Artificial Intelligence              Q
    Q                                                          Q
    Q   Integrating RL " Ensemble Learning " LLMs              Q
    Q                                                          Q
    ZPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPPP]
    """
    print(banner)


def main_menu():
    """Display main menu and handle user interactions."""
    while True:
        print("\n" + "="*60)
        print("MAIN MENU")
        print("="*60)
        print("1. Run RL Environment (CartPole)")
        print("2. Test Classification Agent (DistilBERT)")
        print("3. Test Translation Agent (Opus-MT)")
        print("4. Train RL Agent")
        print("5. View System Info")
        print("0. Exit")
        print("="*60)

        choice = input("\nEnter your choice: ").strip()

        if choice == '1':
            run_rl_environment()
        elif choice == '2':
            test_classification_agent()
        elif choice == '3':
            test_translation_agent()
        elif choice == '4':
            train_rl_agent()
        elif choice == '5':
            show_system_info()
        elif choice == '0':
            print("\n=K Goodbye! Happy learning!\n")
            break
        else:
            print("\nL Invalid choice. Please try again.")


def run_rl_environment():
    """Run the CartPole RL environment."""
    print("\n" + "-"*60)
    print("Running CartPole Environment")
    print("-"*60)

    try:
        env = AutoLearnEnv()
        steps = input("Enter number of steps (default 1000): ").strip()
        steps = int(steps) if steps else 1000

        print(f"\nRunning environment for {steps} steps...")
        print("(Note: Rendering may not work in headless mode)")
        env.run_episode(steps=steps)
        env.close()
        print("\n Environment run completed!")

    except Exception as e:
        print(f"\nL Error: {e}")
        import traceback
        traceback.print_exc()


def test_classification_agent():
    """Test the DistilBERT classification agent."""
    print("\n" + "-"*60)
    print("DistilBERT Classification Agent")
    print("-"*60)
    print("Note: This requires downloading model weights on first run.")

    try:
        from autodaidact.autolearn.agents.distilbert_classification_agent import DistilBERTClassificationAgent

        print("\nInitializing agent...")
        agent = DistilBERTClassificationAgent()

        text = input("\nEnter text to classify (or press Enter for demo): ").strip()
        if not text:
            text = "This is a great product! I really love it."

        print(f"\nClassifying: '{text}'")
        result = agent.classify_text(text)
        print(f"\nResult: {result}")

    except ImportError as e:
        print(f"\nL Import Error: {e}")
        print("Make sure all dependencies are installed: pip install -r autodaidact/requirements.txt")
    except Exception as e:
        print(f"\nL Error: {e}")
        import traceback
        traceback.print_exc()


def test_translation_agent():
    """Test the Opus-MT translation agent."""
    print("\n" + "-"*60)
    print("Opus-MT Translation Agent (English ’ Spanish)")
    print("-"*60)
    print("Note: This requires downloading model weights on first run.")

    try:
        from autodaidact.autolearn.agents.opus_mt_translation_agent import OpusMTTranslationAgent

        print("\nInitializing agent...")
        agent = OpusMTTranslationAgent()

        text = input("\nEnter English text to translate (or press Enter for demo): ").strip()
        if not text:
            text = "Hello, how are you today?"

        print(f"\nTranslating: '{text}'")
        translation = agent.translate_text(text)
        print(f"Translation: '{translation}'")

    except ImportError as e:
        print(f"\nL Import Error: {e}")
        print("Make sure all dependencies are installed: pip install -r autodaidact/requirements.txt")
    except Exception as e:
        print(f"\nL Error: {e}")
        import traceback
        traceback.print_exc()


def train_rl_agent():
    """Train an RL agent."""
    print("\n" + "-"*60)
    print("RL Agent Training")
    print("-"*60)
    print("Note: Training functionality will be implemented in train_agent.py")
    print("\n   This feature is not yet implemented.")
    print("Coming soon: DQN, PPO, and A3C training pipelines!")


def show_system_info():
    """Display system information."""
    print("\n" + "-"*60)
    print("System Information")
    print("-"*60)

    try:
        import torch
        print(f"PyTorch version: {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"CUDA version: {torch.version.cuda}")
            print(f"GPU: {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("PyTorch: Not installed")

    try:
        import transformers
        print(f"Transformers version: {transformers.__version__}")
    except ImportError:
        print("Transformers: Not installed")

    try:
        import gym
        print(f"Gym version: {gym.__version__}")
    except ImportError:
        print("Gym: Not installed")

    print(f"\nPython version: {sys.version}")
    print(f"Platform: {sys.platform}")


if __name__ == "__main__":
    try:
        print_banner()
        main_menu()
    except KeyboardInterrupt:
        print("\n\n=K Interrupted by user. Goodbye!\n")
        sys.exit(0)
    except Exception as e:
        print(f"\nL Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
