# 🧠 Adaptive Path Planning in Dynamic Environments using Reinforcement Learning

This project demonstrates a **Reinforcement Learning (RL)** agent learning to navigate in a **dynamic GridWorld environment** using the **Q-Learning algorithm**.

Unlike traditional static environments, this system introduces **moving obstacles**, requiring the agent to continuously adapt its policy.

---

## 🚀 Features

- ✅ Q-Learning implementation (tabular)
- ✅ Dynamic Grid Environment (moving obstacles)
- ✅ RL Agent vs Random Agent comparison
- ✅ Reward vs Episodes training graph
- ✅ State Value Heatmap visualization
- ✅ Optimal Path extraction
- ✅ 🎬 Animated agent movement (GIF)

---

## 🧩 Problem Statement

Design an intelligent agent that learns to navigate from a **start state** to a **goal state** in a **dynamic environment**, where obstacles move unpredictably.

The agent must:
- Avoid collisions 🚫  
- Adapt to changing conditions 🔄  
- Maximize cumulative reward 🎯  

---

## 🛠️ Tech Stack

- Python  
- NumPy  
- Matplotlib  
- ImageIO  

---

## 📂 Project Structure

gridworld-rl/
│── main.py
│── requirements.txt
│── README.md
│── output/
├── rewards.png
├── heatmap.png
├── path.png
├── animation.gif

---

## ⚙️ Installation

Make sure you have Python 3.9 or newer installed.

Install required libraries:

```bash
pip install -r requirements.txt
python main.py

```

---

## 🧪 Algorithm Overview

- Initialize Q-table
- Observe current state
- Choose action using epsilon-greedy strategy
- Receive reward and update Q-values
- Obstacles move dynamically at each step
- Repeat over multiple episodes
- Extract optimal adaptive policy

---

## 📊 Output

After running the project, the following files will be generated in the output/ folder:

rewards.png → Learning progress over episodes
heatmap.png → State value visualization
path.png → Best path found by agent
animation.gif → Step-by-step agent movement

---

## 📌 Conclusion

The RL agent successfully learns to navigate in a dynamic environment, demonstrating adaptability and intelligent decision-making. Compared to a random agent, it achieves significantly better performance and avoids obstacles efficiently.

---

## 🔮 Future Improvements
- Deep Q-Network (DQN)
- Multi-agent environments
- Real-time interactive UI
- Real-world robotics integration

---

## 👨‍💻 Author

Devansh Singh Jamwal