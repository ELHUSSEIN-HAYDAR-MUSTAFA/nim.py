import math
import random
import time


class Nim():

    def __init__(self, initial=[1, 3, 5, 7]):
        """
        Initialize game board.
        Each game will have P piles, each with a number of objects.
        """
        self.piles = initial.copy()
        self.player = 0
        self.winner = None

    @classmethod
    def available_actions(cls, piles):
        """
        Nim.available_actions(piles) takes a `piles` list and returns
        a set of `(i, j)` tuples where `i` is the pile index and `j`
        is the number of objects to remove.
        """
        actions = set()
        for i, pile in enumerate(piles):
            for j in range(1, pile + 1):
                actions.add((i, j))
        return actions

    @classmethod
    def other_player(cls, player):
        """
        Nim.other_player(player) returns the player that is not `player`.
        """
        return 0 if player == 1 else 1

    def switch_player(self):
        """
        Switch the current player to the other player.
        """
        self.player = Nim.other_player(self.player)

    def move(self, action):
        """
        Makes the move `action` on the board.
        `action` must be a tuple `(i, j)`.
        """
        pile, count = action
        if self.winner is not None:
            raise Exception("Game already won")
        elif pile < 0 or pile >= len(self.piles):
            raise Exception("Invalid pile")
        elif count < 1 or count > self.piles[pile]:
            raise Exception("Invalid number of objects")

        self.piles[pile] -= count
        self.switch_player()

        # Check if the last object was removed
        if sum(self.piles) == 0:
            self.winner = self.player


class NimAI():

    def __init__(self, alpha=0.5, epsilon=0.1):
        """
        Initialize AI with an empty Q-learning dictionary,
        an alpha (learning rate) and an epsilon (exploration rate).
        """
        self.q = dict()
        self.alpha = alpha
        self.epsilon = epsilon

    def update(self, state, action, old_q, reward, future_rewards):
        """
        Update Q-learning model.
        """
        self.q[(tuple(state), action)] = old_q + self.alpha * (reward + future_rewards - old_q)

    def get_q_value(self, state, action):
        """
        Return the Q-value for the state `state` and the action `action`.
        """
        return self.q.get((tuple(state), action), 0)

    def best_future_reward(self, state):
        """
        Return the best Q-value for a state `state`.
        """
        actions = Nim.available_actions(state)
        if not actions:
            return 0
        return max([self.get_q_value(state, action) for action in actions])

    def choose_action(self, state, epsilon=True):
        """
        Choose an action for the current state.
        """
        actions = list(Nim.available_actions(state))
        
        # Epsilon-greedy choice
        if epsilon and random.random() < self.epsilon:
            return random.choice(actions)
        
        best_val = -math.inf
        best_actions = []
        for action in actions:
            val = self.get_q_value(state, action)
            if val > best_val:
                best_val = val
                best_actions = [action]
            elif val == best_val:
                best_actions.append(action)
        
        return random.choice(best_actions)

def train(n):
    """
    Train an AI by playing `n` games against itself.
    """
    ai = NimAI()

    for i in range(n):
        game = Nim()
        state = game.piles.copy()
        action = ai.choose_action(state)
        
        while True:
            # Track state and action
            last_state = state.copy()
            last_action = action
            
            # Make move
            game.move(action)
            new_state = game.piles.copy()
            
            # If game over, update AI
            if game.winner is not None:
                ai.update(last_state, last_action, ai.get_q_value(last_state, last_action), -1, 0)
                ai.update(state, action, ai.get_q_value(state, action), 1, 0) # This part varies based on implementation
                break
            
            # If game not over, AI takes next action
            state = new_state
            action = ai.choose_action(state)
            
            # Update Q-value
            reward = 0
            ai.update(last_state, last_action, ai.get_q_value(last_state, last_action), reward, ai.best_future_reward(new_state))

    return ai
