from abc import ABC, abstractmethod
from loguru import logger
import csv
import math
import os
from dataclasses import dataclass

import numpy as np
import matplotlib.pyplot as plt


class Bandit(ABC):
    ##==== DO NOT REMOVE ANYTHING FROM THIS CLASS ====##

    @abstractmethod
    def __init__(self, p):
        pass

    @abstractmethod
    def __repr__(self):
        pass

    @abstractmethod
    def pull(self):
        pass

    @abstractmethod
    def update(self):
        pass

    @abstractmethod
    def experiment(self):
        pass

    @abstractmethod
    def report(self):
        # store data in csv
        # print average reward (use f strings to make it informative)
        # print average regret (use f strings to make it informative)
        pass

#--------------------------------------#


class Visualization:
    """Utility class for generating plots for the bandit experiments."""

    def __init__(self, algorithms):
        self.algorithms = algorithms

    def plot1(self):
        """Visualize the learning process of each algorithm: linear and log x-scale."""
        for algo in self.algorithms:
            x = np.arange(1, algo.num_trials + 1)
            cum_avg = np.cumsum(algo.rewards) / x

            plt.figure(figsize=(10, 5))
            plt.plot(x, cum_avg, label=f"{algo.name} cumulative average reward")
            plt.axhline(algo.best_mean, linestyle="--", label="Optimal expected reward")
            plt.xlabel("Trial")
            plt.ylabel("Cumulative average reward")
            plt.title(f"{algo.name} learning process (linear scale)")
            plt.legend()
            plt.tight_layout()
            plt.savefig(f"{algo.name.lower().replace(' ', '_')}_learning_linear.png")
            plt.close()

            plt.figure(figsize=(10, 5))
            plt.semilogx(x, cum_avg, label=f"{algo.name} cumulative average reward")
            plt.axhline(algo.best_mean, linestyle="--", label="Optimal expected reward")
            plt.xlabel("Trial (log scale)")
            plt.ylabel("Cumulative average reward")
            plt.title(f"{algo.name} learning process (log scale)")
            plt.legend()
            plt.tight_layout()
            plt.savefig(f"{algo.name.lower().replace(' ', '_')}_learning_log.png")
            plt.close()

    def plot2(self):
        """Compare cumulative rewards and cumulative regrets of the algorithms."""
        plt.figure(figsize=(10, 5))
        for algo in self.algorithms:
            plt.plot(np.cumsum(algo.rewards), label=f"{algo.name}")
        plt.xlabel("Trial")
        plt.ylabel("Cumulative reward")
        plt.title("Cumulative reward comparison")
        plt.legend()
        plt.tight_layout()
        plt.savefig("comparison_cumulative_rewards.png")
        plt.close()

        plt.figure(figsize=(10, 5))
        for algo in self.algorithms:
            plt.plot(np.cumsum(algo.regrets), label=f"{algo.name}")
        plt.xlabel("Trial")
        plt.ylabel("Cumulative regret")
        plt.title("Cumulative regret comparison")
        plt.legend()
        plt.tight_layout()
        plt.savefig("comparison_cumulative_regrets.png")
        plt.close()

#--------------------------------------#


class EpsilonGreedy(Bandit):
    """Epsilon-greedy algorithm with epsilon decay 1/t."""

    def __init__(self, p, num_trials=20000, reward_std=1.0, seed=42):
        self.p = np.array(p, dtype=float)
        self.num_trials = num_trials
        self.reward_std = reward_std
        self.rng = np.random.default_rng(seed)
        self.name = "Epsilon Greedy"

        self.n_bandits = len(self.p)
        self.counts = np.zeros(self.n_bandits, dtype=int)
        self.estimates = np.zeros(self.n_bandits, dtype=float)
        self.rewards = []
        self.regrets = []
        self.actions = []
        self.rows = []
        self.best_idx = int(np.argmax(self.p))
        self.best_mean = float(self.p[self.best_idx])

    def __repr__(self):
        return f"EpsilonGreedy(p={self.p.tolist()}, num_trials={self.num_trials})"

    def pull(self, bandit_idx):
        return float(self.rng.normal(loc=self.p[bandit_idx], scale=self.reward_std))

    def update(self, bandit_idx, reward):
        self.counts[bandit_idx] += 1
        n = self.counts[bandit_idx]
        self.estimates[bandit_idx] += (reward - self.estimates[bandit_idx]) / n

    def experiment(self):
        logger.info(f"Starting {self.name} experiment with {self.num_trials} trials")

        for t in range(1, self.num_trials + 1):
            epsilon = 1.0 / t

            if t <= self.n_bandits:
                bandit_idx = t - 1
            elif self.rng.random() < epsilon:
                bandit_idx = int(self.rng.integers(self.n_bandits))
            else:
                bandit_idx = int(np.argmax(self.estimates))

            reward = self.pull(bandit_idx)
            self.update(bandit_idx, reward)

            regret = self.best_mean - self.p[bandit_idx]
            self.rewards.append(reward)
            self.regrets.append(regret)
            self.actions.append(bandit_idx)
            self.rows.append({
                "Bandit": bandit_idx,
                "Reward": reward,
                "Algorithm": self.name,
            })

        logger.info(f"Finished {self.name} experiment")

    def report(self):
        filename = "epsilon_greedy_rewards.csv"
        with open(filename, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["Bandit", "Reward", "Algorithm"])
            writer.writeheader()
            writer.writerows(self.rows)

        cumulative_reward = float(np.sum(self.rewards))
        cumulative_regret = float(np.sum(self.regrets))
        average_reward = float(np.mean(self.rewards))
        average_regret = float(np.mean(self.regrets))

        logger.info(f"{self.name} cumulative reward: {cumulative_reward:.4f}")
        logger.info(f"{self.name} cumulative regret: {cumulative_regret:.4f}")
        logger.info(f"{self.name} average reward per trial: {average_reward:.4f}")
        logger.info(f"{self.name} average regret per trial: {average_regret:.4f}")
        logger.info(f"{self.name} reward history saved to {filename}")

#--------------------------------------#


class ThompsonSampling(Bandit):
    """Thompson Sampling with Normal prior and known precision."""

    def __init__(self, p, num_trials=20000, reward_precision=1.0, prior_mean=0.0, prior_precision=1.0, seed=123):
        self.p = np.array(p, dtype=float)
        self.num_trials = num_trials
        self.reward_precision = reward_precision
        self.reward_std = 1.0 / math.sqrt(reward_precision)
        self.prior_mean = prior_mean
        self.prior_precision = prior_precision
        self.rng = np.random.default_rng(seed)
        self.name = "Thompson Sampling"

        self.n_bandits = len(self.p)
        self.posterior_mean = np.full(self.n_bandits, float(prior_mean))
        self.posterior_precision = np.full(self.n_bandits, float(prior_precision))
        self.sum_rewards = np.zeros(self.n_bandits, dtype=float)
        self.counts = np.zeros(self.n_bandits, dtype=int)
        self.rewards = []
        self.regrets = []
        self.actions = []
        self.rows = []
        self.best_idx = int(np.argmax(self.p))
        self.best_mean = float(self.p[self.best_idx])

    def __repr__(self):
        return (
            "ThompsonSampling("
            f"p={self.p.tolist()}, num_trials={self.num_trials}, "
            f"reward_precision={self.reward_precision})"
        )

    def pull(self, bandit_idx):
        return float(self.rng.normal(loc=self.p[bandit_idx], scale=self.reward_std))

    def update(self, bandit_idx, reward):
        self.counts[bandit_idx] += 1
        self.sum_rewards[bandit_idx] += reward
        post_precision = self.prior_precision + self.counts[bandit_idx] * self.reward_precision
        post_mean = (
            self.prior_precision * self.prior_mean
            + self.reward_precision * self.sum_rewards[bandit_idx]
        ) / post_precision
        self.posterior_precision[bandit_idx] = post_precision
        self.posterior_mean[bandit_idx] = post_mean

    def experiment(self):
        logger.info(
            f"Starting {self.name} experiment with {self.num_trials} trials and known precision {self.reward_precision}"
        )

        for _ in range(self.num_trials):
            sampled_means = self.rng.normal(
                loc=self.posterior_mean,
                scale=1.0 / np.sqrt(self.posterior_precision),
            )
            bandit_idx = int(np.argmax(sampled_means))
            reward = self.pull(bandit_idx)
            self.update(bandit_idx, reward)

            regret = self.best_mean - self.p[bandit_idx]
            self.rewards.append(reward)
            self.regrets.append(regret)
            self.actions.append(bandit_idx)
            self.rows.append({
                "Bandit": bandit_idx,
                "Reward": reward,
                "Algorithm": self.name,
            })

        logger.info(f"Finished {self.name} experiment")

    def report(self):
        filename = "thompson_sampling_rewards.csv"
        with open(filename, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["Bandit", "Reward", "Algorithm"])
            writer.writeheader()
            writer.writerows(self.rows)

        cumulative_reward = float(np.sum(self.rewards))
        cumulative_regret = float(np.sum(self.regrets))
        average_reward = float(np.mean(self.rewards))
        average_regret = float(np.mean(self.regrets))

        logger.info(f"{self.name} cumulative reward: {cumulative_reward:.4f}")
        logger.info(f"{self.name} cumulative regret: {cumulative_regret:.4f}")
        logger.info(f"{self.name} average reward per trial: {average_reward:.4f}")
        logger.info(f"{self.name} average regret per trial: {average_regret:.4f}")
        logger.info(f"{self.name} reward history saved to {filename}")



def comparison():
    """Run both algorithms, create reports, save combined CSV, and generate plots."""
    bandit_reward = [1, 2, 3, 4]
    number_of_trials = 20000

    eg = EpsilonGreedy(p=bandit_reward, num_trials=number_of_trials)
    ts = ThompsonSampling(
        p=bandit_reward,
        num_trials=number_of_trials,
        reward_precision=1.0,
        prior_mean=0.0,
        prior_precision=1.0,
    )

    eg.experiment()
    ts.experiment()

    eg.report()
    ts.report()

    combined_csv = "bandit_rewards.csv"
    with open(combined_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["Bandit", "Reward", "Algorithm"])
        writer.writeheader()
        writer.writerows(eg.rows + ts.rows)
    logger.info(f"Combined reward history saved to {combined_csv}")

    vis = Visualization([eg, ts])
    vis.plot1()
    vis.plot2()
    logger.info("All required plots have been generated")

    best_eg_bandit = int(np.argmax(eg.counts))
    best_ts_bandit = int(np.argmax(ts.counts))
    logger.info(f"Most selected bandit by {eg.name}: {best_eg_bandit} with estimated value {eg.estimates[best_eg_bandit]:.4f}")
    logger.info(
        f"Most selected bandit by {ts.name}: {best_ts_bandit} with posterior mean {ts.posterior_mean[best_ts_bandit]:.4f}"
    )

    return eg, ts


if __name__ == '__main__':
    logger.debug("debug message")
    logger.info("info message")
    logger.warning("warning message")
    logger.error("error message")
    logger.critical("critical message")

    comparison()
