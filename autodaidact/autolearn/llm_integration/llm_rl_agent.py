"""
LLM-RL Integration

This module integrates Large Language Models with Reinforcement Learning agents
for enhanced reasoning, exploration, and decision-making.
"""

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from autodaidact.autolearn.agents.base_agent import BaseAgent


class LLMGuidedAgent(BaseAgent):
    """
    RL agent that uses LLM for high-level reasoning and guidance.

    The LLM provides strategic advice, exploration hints, and goal suggestions
    while the RL agent handles low-level control.
    """

    def __init__(
        self,
        base_agent,
        llm_model_name="gpt2",
        use_llm_prob=0.2,
        device=None,
    ):
        """
        Initialize LLM-guided agent.

        Parameters:
            base_agent: Base RL agent
            llm_model_name (str): Hugging Face model name
            use_llm_prob (float): Probability of consulting LLM
            device: Device to use
        """
        super().__init__()
        self.base_agent = base_agent
        self.use_llm_prob = use_llm_prob

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Initialize LLM
        print(f"Loading LLM: {llm_model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(llm_model_name)
        self.llm = AutoModelForCausalLM.from_pretrained(llm_model_name).to(
            self.device
        )

        # Set pad token if not set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Episode history for context
        self.episode_history = []

    def select_action(self, state, training=True):
        """
        Select action with optional LLM guidance.

        Parameters:
            state: Current state
            training (bool): Whether in training mode

        Returns:
            Selected action
        """
        # Decide whether to use LLM
        if training and np.random.random() < self.use_llm_prob:
            # Get LLM advice
            llm_action = self._get_llm_action(state)
            if llm_action is not None:
                return llm_action

        # Use base agent
        return self.base_agent.select_action(state, training)

    def _get_llm_action(self, state):
        """
        Get action suggestion from LLM.

        Parameters:
            state: Current state

        Returns:
            Suggested action or None
        """
        # Create prompt with state description
        prompt = self._create_prompt(state)

        # Generate LLM response
        inputs = self.tokenizer(prompt, return_tensors="pt", padding=True).to(
            self.device
        )

        with torch.no_grad():
            outputs = self.llm.generate(
                **inputs, max_new_tokens=50, do_sample=True, temperature=0.7
            )

        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Parse action from response
        action = self._parse_action(response)

        return action

    def _create_prompt(self, state):
        """
        Create LLM prompt from state.

        Parameters:
            state: Current state

        Returns:
            str: Prompt text
        """
        state_str = f"State: {state}"

        # Include recent history
        history_str = ""
        if self.episode_history:
            recent = self.episode_history[-3:]
            history_str = "Recent actions: " + ", ".join([str(a) for a in recent])

        prompt = f"""You are an AI agent in a reinforcement learning environment.
{state_str}
{history_str}
What action should you take next? Choose action number:"""

        return prompt

    def _parse_action(self, response):
        """
        Parse action from LLM response.

        Parameters:
            response (str): LLM response text

        Returns:
            Action or None
        """
        # Simple parsing: look for numbers
        import re

        numbers = re.findall(r"\d+", response)
        if numbers:
            try:
                action = int(numbers[0])
                # Validate action is in valid range
                if hasattr(self.base_agent, "action_size"):
                    if 0 <= action < self.base_agent.action_size:
                        return action
            except:
                pass

        return None

    def learn(self, state, action, reward, next_state, done):
        """
        Update base agent and track history.

        Parameters:
            state: State before action
            action: Action taken
            reward: Reward received
            next_state: State after action
            done: Whether episode ended
        """
        self.episode_history.append(action)

        if done:
            self.episode_history = []

        self.base_agent.learn(state, action, reward, next_state, done)

    def reset(self):
        """Reset agent for new episode."""
        self.episode_history = []
        self.base_agent.reset()


class LLMReasoningAgent:
    """
    Agent that uses LLM for explicit reasoning about states and actions.

    Maintains a verbal reasoning trace to improve decision quality.
    """

    def __init__(self, base_agent, llm_model_name="gpt2"):
        """
        Initialize LLM reasoning agent.

        Parameters:
            base_agent: Base RL agent
            llm_model_name (str): HuggingFace model name
        """
        self.base_agent = base_agent

        # Initialize LLM
        self.tokenizer = AutoTokenizer.from_pretrained(llm_model_name)
        self.llm = AutoModelForCausalLM.from_pretrained(llm_model_name)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.reasoning_history = []

    def reason_about_state(self, state, possible_actions):
        """
        Generate reasoning about current state.

        Parameters:
            state: Current state
            possible_actions (list): List of possible actions

        Returns:
            str: Reasoning text
        """
        prompt = f"""Analyze this state and suggest the best action:
State: {state}
Possible actions: {possible_actions}
Reasoning:"""

        inputs = self.tokenizer(prompt, return_tensors="pt", padding=True)

        with torch.no_grad():
            outputs = self.llm.generate(
                **inputs, max_new_tokens=100, do_sample=True, temperature=0.7
            )

        reasoning = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        self.reasoning_history.append(reasoning)

        return reasoning

    def select_action_with_reasoning(self, state, possible_actions):
        """
        Select action after reasoning.

        Parameters:
            state: Current state
            possible_actions (list): Possible actions

        Returns:
            int: Selected action
        """
        # Generate reasoning
        reasoning = self.reason_about_state(state, possible_actions)

        # Use base agent with reasoning context
        action = self.base_agent.select_action(state, training=True)

        return action


class LLMExplorationGuide:
    """
    Uses LLM to guide exploration in RL.

    Suggests interesting states to visit or strategies to try.
    """

    def __init__(self, llm_model_name="gpt2"):
        """
        Initialize LLM exploration guide.

        Parameters:
            llm_model_name (str): HuggingFace model name
        """
        self.tokenizer = AutoTokenizer.from_pretrained(llm_model_name)
        self.llm = AutoModelForCausalLM.from_pretrained(llm_model_name)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.exploration_suggestions = []

    def suggest_exploration_strategy(self, env_description, current_performance):
        """
        Suggest exploration strategy based on environment and performance.

        Parameters:
            env_description (str): Description of environment
            current_performance (float): Current agent performance

        Returns:
            str: Exploration suggestion
        """
        prompt = f"""Environment: {env_description}
Current performance: {current_performance}
Suggest an exploration strategy to improve learning:"""

        inputs = self.tokenizer(prompt, return_tensors="pt", padding=True)

        with torch.no_grad():
            outputs = self.llm.generate(
                **inputs, max_new_tokens=100, do_sample=True, temperature=0.8
            )

        suggestion = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        self.exploration_suggestions.append(suggestion)

        return suggestion

    def generate_subgoals(self, main_goal, n_subgoals=3):
        """
        Generate subgoals to achieve main goal.

        Parameters:
            main_goal (str): Main goal description
            n_subgoals (int): Number of subgoals to generate

        Returns:
            list: List of subgoal descriptions
        """
        prompt = f"""Main goal: {main_goal}
Generate {n_subgoals} subgoals to achieve this:
1."""

        inputs = self.tokenizer(prompt, return_tensors="pt", padding=True)

        with torch.no_grad():
            outputs = self.llm.generate(
                **inputs, max_new_tokens=150, do_sample=True, temperature=0.7
            )

        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Parse subgoals
        subgoals = []
        lines = response.split("\n")
        for line in lines:
            if line.strip() and any(line.startswith(str(i)) for i in range(1, 10)):
                subgoals.append(line.strip())

        return subgoals[:n_subgoals]


class HybridLLMRLAgent(BaseAgent):
    """
    Hybrid agent that combines LLM world model with RL policy.

    LLM predicts outcomes, RL agent learns from predictions and actual results.
    """

    def __init__(
        self,
        rl_agent,
        llm_model_name="gpt2",
        use_llm_predictions=True,
    ):
        """
        Initialize hybrid LLM-RL agent.

        Parameters:
            rl_agent: RL agent
            llm_model_name (str): LLM model name
            use_llm_predictions (bool): Whether to use LLM predictions
        """
        super().__init__()
        self.rl_agent = rl_agent
        self.use_llm_predictions = use_llm_predictions

        # Initialize LLM
        self.tokenizer = AutoTokenizer.from_pretrained(llm_model_name)
        self.llm = AutoModelForCausalLM.from_pretrained(llm_model_name)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def predict_outcome(self, state, action):
        """
        Use LLM to predict outcome of action.

        Parameters:
            state: Current state
            action: Proposed action

        Returns:
            dict: Predicted next state and reward
        """
        prompt = f"""State: {state}
Action: {action}
Predict the next state and reward:
Next state:"""

        inputs = self.tokenizer(prompt, return_tensors="pt", padding=True)

        with torch.no_grad():
            outputs = self.llm.generate(
                **inputs, max_new_tokens=50, do_sample=False
            )

        prediction = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # Parse prediction (simplified)
        return {"prediction_text": prediction}

    def select_action(self, state, training=True):
        """
        Select action using RL agent (optionally with LLM predictions).

        Parameters:
            state: Current state
            training (bool): Training mode

        Returns:
            Selected action
        """
        return self.rl_agent.select_action(state, training)

    def learn(self, state, action, reward, next_state, done):
        """
        Learn from experience and LLM predictions.

        Parameters:
            state: State before action
            action: Action taken
            reward: Reward received
            next_state: State after action
            done: Whether episode ended
        """
        if self.use_llm_predictions:
            # Get LLM prediction
            prediction = self.predict_outcome(state, action)
            # Could use prediction for auxiliary learning
            # For now, just train RL agent normally

        self.rl_agent.learn(state, action, reward, next_state, done)

    def reset(self):
        """Reset agent."""
        self.rl_agent.reset()
