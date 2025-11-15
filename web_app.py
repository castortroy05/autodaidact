"""
AutoDAIdact Web Interface

A Flask-based web application for interacting with AutoDAIdact's
autodidactic AI system.
"""

from flask import Flask, render_template, jsonify, request, Response
from flask_cors import CORS
import sys
import os
import json
import threading
import time
import numpy as np
from queue import Queue

# Add autodaidact to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'autodaidact'))

app = Flask(__name__)
CORS(app)

# Training state
training_active = False
training_data = Queue()
current_agent = None
current_env = None


@app.route('/')
def index():
    """Main dashboard."""
    return render_template('index.html')


@app.route('/api/features')
def get_features():
    """Get list of available features."""
    features = {
        'rl_algorithms': [
            {'id': 'dqn', 'name': 'Deep Q-Network', 'description': 'Experience replay and target networks'},
            {'id': 'ppo', 'name': 'Proximal Policy Optimization', 'description': 'Actor-critic with clipped objectives'},
            {'id': 'a3c', 'name': 'A3C', 'description': 'Asynchronous advantage actor-critic'},
            {'id': 'sac', 'name': 'Soft Actor-Critic', 'description': 'Maximum entropy RL for continuous control'},
        ],
        'ensemble_methods': [
            {'id': 'voting', 'name': 'Voting Ensemble', 'description': 'Majority voting for robust decisions'},
            {'id': 'averaging', 'name': 'Averaging Ensemble', 'description': 'Weighted action averaging'},
            {'id': 'stacking', 'name': 'Stacking Ensemble', 'description': 'Meta-learner combination'},
        ],
        'autodidactic': [
            {'id': 'curriculum', 'name': 'Curriculum Learning', 'description': 'Progressive difficulty increase'},
            {'id': 'meta', 'name': 'Meta-Learning (MAML)', 'description': 'Fast task adaptation'},
            {'id': 'self_improve', 'name': 'Self-Improvement', 'description': 'Autonomous weakness detection'},
        ],
        'llm_integration': [
            {'id': 'llm_guided', 'name': 'LLM-Guided Agent', 'description': 'Strategic reasoning and guidance'},
            {'id': 'llm_reasoning', 'name': 'LLM Reasoning', 'description': 'Explicit verbal reasoning'},
        ],
        'environments': [
            {'id': 'cartpole', 'name': 'CartPole-v1', 'description': 'Classic control problem'},
            {'id': 'gridworld', 'name': 'GridWorld', 'description': 'Custom grid-based navigation'},
            {'id': 'textworld', 'name': 'TextWorld', 'description': 'Text-based adventure'},
        ]
    }
    return jsonify(features)


@app.route('/api/train', methods=['POST'])
def start_training():
    """Start training an agent."""
    global training_active, current_agent, current_env

    data = request.json
    agent_type = data.get('agent', 'dqn')
    env_name = data.get('env', 'CartPole-v1')
    episodes = data.get('episodes', 100)

    if training_active:
        return jsonify({'error': 'Training already in progress'}), 400

    # Start training in background thread
    training_active = True
    thread = threading.Thread(
        target=run_training,
        args=(agent_type, env_name, episodes)
    )
    thread.daemon = True
    thread.start()

    return jsonify({'status': 'Training started', 'agent': agent_type, 'episodes': episodes})


@app.route('/api/training/status')
def training_status():
    """Get current training status."""
    return jsonify({
        'active': training_active,
        'agent': current_agent,
        'env': current_env
    })


@app.route('/api/training/stream')
def training_stream():
    """Stream training progress."""
    def generate():
        while True:
            if not training_data.empty():
                data = training_data.get()
                yield f"data: {json.dumps(data)}\n\n"
            else:
                time.sleep(0.1)

    return Response(generate(), mimetype='text/event-stream')


@app.route('/api/demo/<demo_type>', methods=['POST'])
def run_demo(demo_type):
    """Run a specific demo."""
    try:
        if demo_type == 'cartpole':
            result = demo_cartpole()
        elif demo_type == 'gridworld':
            result = demo_gridworld()
        elif demo_type == 'ensemble':
            result = demo_ensemble()
        elif demo_type == 'curriculum':
            result = demo_curriculum()
        else:
            return jsonify({'error': 'Unknown demo type'}), 400

        return jsonify(result)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/api/stats')
def get_stats():
    """Get system statistics."""
    import torch

    stats = {
        'pytorch_version': torch.__version__ if 'torch' in sys.modules else 'Not installed',
        'cuda_available': torch.cuda.is_available() if 'torch' in sys.modules else False,
        'python_version': sys.version,
    }

    try:
        import transformers
        stats['transformers_version'] = transformers.__version__
    except:
        stats['transformers_version'] = 'Not installed'

    try:
        import gym
        stats['gym_version'] = gym.__version__
    except:
        stats['gym_version'] = 'Not installed'

    return jsonify(stats)


def run_training(agent_type, env_name, episodes):
    """Run training in background thread."""
    global training_active, current_agent, current_env

    try:
        import gym
        from autodaidact.autolearn.agents.dqn_agent import DQNAgent
        from autodaidact.autolearn.agents.ppo_agent import PPOAgent
        from autodaidact.autolearn.agents.a3c_agent import A3CAgent

        current_agent = agent_type
        current_env = env_name

        # Create environment
        env = gym.make(env_name)
        state_size = env.observation_space.shape[0]
        action_size = env.action_space.n

        # Create agent
        if agent_type == 'dqn':
            agent = DQNAgent(state_size=state_size, action_size=action_size)
        elif agent_type == 'ppo':
            agent = PPOAgent(state_size=state_size, action_size=action_size)
        elif agent_type == 'a3c':
            agent = A3CAgent(state_size=state_size, action_size=action_size)
        else:
            agent = DQNAgent(state_size=state_size, action_size=action_size)

        # Training loop
        rewards_history = []

        for episode in range(episodes):
            state = env.reset()
            episode_reward = 0
            done = False
            steps = 0

            while not done:
                action = agent.select_action(state, training=True)
                next_state, reward, done, _ = env.step(action)
                agent.learn(state, action, reward, next_state, done)

                episode_reward += reward
                state = next_state
                steps += 1

                if steps > 500:
                    break

            rewards_history.append(episode_reward)

            # Calculate moving average
            if len(rewards_history) >= 10:
                moving_avg = np.mean(rewards_history[-10:])
            else:
                moving_avg = np.mean(rewards_history)

            # Send progress update
            training_data.put({
                'episode': episode + 1,
                'reward': float(episode_reward),
                'moving_avg': float(moving_avg),
                'steps': steps
            })

            time.sleep(0.01)  # Small delay for UI responsiveness

        env.close()

        # Final update
        training_data.put({
            'complete': True,
            'final_avg': float(np.mean(rewards_history[-10:])),
            'total_episodes': episodes
        })

    except Exception as e:
        training_data.put({
            'error': str(e)
        })

    finally:
        training_active = False
        current_agent = None
        current_env = None


def demo_cartpole():
    """Run CartPole demo."""
    import gym
    from autodaidact.autolearn.agents.dqn_agent import DQNAgent

    env = gym.make('CartPole-v1')
    agent = DQNAgent(state_size=4, action_size=2)

    results = []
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

        results.append({
            'episode': ep + 1,
            'reward': float(episode_reward),
            'steps': steps
        })

    env.close()

    return {
        'status': 'success',
        'results': results,
        'avg_reward': float(np.mean([r['reward'] for r in results]))
    }


def demo_gridworld():
    """Run GridWorld demo."""
    from autodaidact.autolearn.envs.custom.gridworld import GridWorld

    env = GridWorld(grid_size=5, n_obstacles=3)

    results = []
    for ep in range(3):
        state = env.reset()
        episode_reward = 0
        done = False
        steps = 0

        while not done and steps < 50:
            action = env.action_space.sample()
            next_state, reward, done, _ = env.step(action)
            episode_reward += reward
            steps += 1

        results.append({
            'episode': ep + 1,
            'reward': float(episode_reward),
            'steps': steps,
            'success': done
        })

    env.close()

    return {
        'status': 'success',
        'results': results
    }


def demo_ensemble():
    """Run ensemble demo."""
    import gym
    from autodaidact.autolearn.agents.dqn_agent import DQNAgent
    from autodaidact.autolearn.ensemble.ensemble_agent import VotingEnsemble

    env = gym.make('CartPole-v1')
    agents = [DQNAgent(state_size=4, action_size=2) for _ in range(3)]
    ensemble = VotingEnsemble(agents, weighted=False)

    results = []
    for ep in range(5):
        state = env.reset()
        episode_reward = 0
        done = False

        while not done:
            action = ensemble.select_action(state, training=True)
            next_state, reward, done, _ = env.step(action)
            ensemble.learn(state, action, reward, next_state, done)
            episode_reward += reward
            state = next_state

        results.append({
            'episode': ep + 1,
            'reward': float(episode_reward)
        })

    env.close()

    return {
        'status': 'success',
        'results': results,
        'avg_reward': float(np.mean([r['reward'] for r in results]))
    }


def demo_curriculum():
    """Run curriculum learning demo."""
    import gym
    from autodaidact.autolearn.autodidactic.curriculum_learning import ThresholdScheduler, CurriculumEnvironment

    env = gym.make('CartPole-v1')
    scheduler = ThresholdScheduler(thresholds=[150, 300, 450])

    difficulty_params = [
        {"description": "Easy"},
        {"description": "Medium"},
        {"description": "Hard"}
    ]

    curriculum_env = CurriculumEnvironment(env, scheduler, difficulty_params)

    results = []
    for ep in range(20):
        state = curriculum_env.reset()
        episode_reward = 0
        done = False

        while not done:
            action = env.action_space.sample()
            next_state, reward, done, _ = curriculum_env.step(action)
            episode_reward += reward
            state = next_state

        curriculum_env.update_curriculum(episode_reward)

        results.append({
            'episode': ep + 1,
            'reward': float(episode_reward),
            'level': scheduler.get_current_level()
        })

    curriculum_env.close()

    return {
        'status': 'success',
        'results': results
    }


if __name__ == '__main__':
    print("\n" + "="*70)
    print("🌐 AutoDAIdact Web Interface")
    print("="*70)
    print("\n✨ Starting web server...")
    print("📍 Open your browser to: http://localhost:5000")
    print("\nPress Ctrl+C to stop the server\n")

    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
