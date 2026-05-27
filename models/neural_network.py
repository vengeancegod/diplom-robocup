import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
import numpy as np

class AttentionLayer(layers.Layer):

    def __init__(self, units):
        super(AttentionLayer, self).__init__()
        self.W = layers.Dense(units)
        self.V = layers.Dense(1)
    
    def call(self, features):
        score = tf.nn.tanh(self.W(features))
        attention_weights = tf.nn.softmax(self.V(score), axis=1)
        context_vector = attention_weights * features
        context_vector = tf.reduce_sum(context_vector, axis=1)
        return context_vector, attention_weights

class MultiHeadSelfAttention(layers.Layer):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.projection_dim = embed_dim // num_heads
        
        self.query_dense = layers.Dense(embed_dim)
        self.key_dense = layers.Dense(embed_dim)
        self.value_dense = layers.Dense(embed_dim)
        self.combine_heads = layers.Dense(embed_dim)
    
    def attention(self, query, key, value):
        score = tf.matmul(query, key, transpose_b=True)
        dim_key = tf.cast(tf.shape(key)[-1], tf.float32)
        scaled_score = score / tf.math.sqrt(dim_key)
        weights = tf.nn.softmax(scaled_score, axis=-1)
        output = tf.matmul(weights, value)
        return output, weights
    
    def separate_heads(self, x, batch_size):
        x = tf.reshape(x, (batch_size, -1, self.num_heads, self.projection_dim))
        return tf.transpose(x, perm=[0, 2, 1, 3])
    
    def call(self, inputs):
        batch_size = tf.shape(inputs)[0]
        query = self.query_dense(inputs)
        key = self.key_dense(inputs)
        value = self.value_dense(inputs)
        
        query = self.separate_heads(query, batch_size)
        key = self.separate_heads(key, batch_size)
        value = self.separate_heads(value, batch_size)
        
        attention, weights = self.attention(query, key, value)
        attention = tf.transpose(attention, perm=[0, 2, 1, 3])
        concat_attention = tf.reshape(attention, (batch_size, -1, self.embed_dim))
        output = self.combine_heads(concat_attention)
        return output

class RescueAgentNetwork(Model):
    def __init__(self,  state_dim,action_dim,hidden_dims=(256, 192, 128),use_attention=True,dropout_rate=0.3):
        super().__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.use_attention = use_attention

        self.input_norm = layers.LayerNormalization()

        if use_attention:
            self.group_size = 10
            self.num_groups = max(2, state_dim // self.group_size)
            self.attention = MultiHeadSelfAttention(embed_dim=64, num_heads=4)
            self.attention_proj = layers.Dense(64, activation='relu')
        
        self.dense_layers = []
        for i, dim in enumerate(hidden_dims):
            self.dense_layers.append(layers.Dense(dim, activation='relu', kernel_regularizer=keras.regularizers.l2(0.001), name=f'dense_{i}'))
            self.dense_layers.append(layers.BatchNormalization())
            self.dense_layers.append(layers.Dropout(dropout_rate))

        self.value_stream = layers.Dense(128, activation='relu')
        self.value = layers.Dense(1, name='value')
        
        self.advantage_stream = layers.Dense(128, activation='relu')
        self.advantage = layers.Dense(action_dim, name='advantage')
    
    def call(self, states, training=False):
        x = self.input_norm(states)

        if self.use_attention:
            attend_features = self.num_groups * self.group_size
            x_groups = tf.reshape(x[:, :attend_features], (-1, self.num_groups, self.group_size))
            attended = self.attention(x_groups)
            x = tf.reduce_mean(attended, axis=1)
            x = self.attention_proj(x)
        
        for layer in self.dense_layers:
            x = layer(x, training=training)

        value = self.value_stream(x)
        value = self.value(value)
        
        advantage = self.advantage_stream(x)
        advantage = self.advantage(advantage)

        q_values = value + (advantage - tf.reduce_mean(advantage, axis=1, keepdims=True))
        
        return q_values

class PolicyGradientNetwork(Model):

    def __init__(self, state_dim, action_dim, hidden_dims=(256, 192, 128)):
        super().__init__()
        
        self.input_norm = layers.LayerNormalization()

        self.feature_layers = []
        for dim in hidden_dims:
            self.feature_layers.append(layers.Dense(dim, activation='relu'))
            self.feature_layers.append(layers.BatchNormalization())
            self.feature_layers.append(layers.Dropout(0.3))

        self.policy_dense = layers.Dense(128, activation='relu')
        self.policy_output = layers.Dense(action_dim, activation='softmax')

        self.value_dense = layers.Dense(128, activation='relu')
        self.value_output = layers.Dense(1)
    
    def call(self, states, training=False):
        x = self.input_norm(states)
        
        for layer in self.feature_layers:
            x = layer(x, training=training)
        
        policy = self.policy_dense(x)
        action_probs = self.policy_output(policy)

        value = self.value_dense(x)
        state_value = self.value_output(value)
        
        return action_probs, state_value

def create_rescue_agent_model(state_dim,  action_dim,  model_type='dqn', use_attention=True):
    if model_type == 'dqn':
        model = RescueAgentNetwork(
            state_dim=state_dim,
            action_dim=action_dim,
            use_attention=use_attention
        )
    elif model_type == 'policy_gradient':
        model = PolicyGradientNetwork(
            state_dim=state_dim,
            action_dim=action_dim
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    return model

class PrioritizedReplayBuffer:

    def __init__(self, capacity=10000, alpha=0.6):
        self.capacity = capacity
        self.alpha = alpha
        self.buffer = []
        self.priorities = []
        self.position = 0
    
    def add(self, state, action, reward, next_state, done):
        max_priority = max(self.priorities) if self.priorities else 1.0
        
        if len(self.buffer) < self.capacity:
            self.buffer.append((state, action, reward, next_state, done))
            self.priorities.append(max_priority)
        else:
            self.buffer[self.position] = (state, action, reward, next_state, done)
            self.priorities[self.position] = max_priority
        
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size, beta=0.4):
        priorities = np.array(self.priorities)
        probabilities = priorities ** self.alpha
        probabilities /= probabilities.sum()
        
        indices = np.random.choice(len(self.buffer), batch_size, p=probabilities)
        samples = [self.buffer[idx] for idx in indices]

        total = len(self.buffer)
        weights = (total * probabilities[indices]) ** (-beta)
        weights /= weights.max()
        
        batch = list(zip(*samples))
        states = np.array(batch[0])
        actions = np.array(batch[1])
        rewards = np.array(batch[2])
        next_states = np.array(batch[3])
        dones = np.array(batch[4])
        
        return states, actions, rewards, next_states, dones, indices, weights
    
    def update_priorities(self, indices, priorities):
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority
    
    def __len__(self):
        return len(self.buffer)


def soft_update(target_model, online_model, tau: float = 0.005):
    for t_var, o_var in zip(target_model.trainable_variables,
                             online_model.trainable_variables):
        t_var.assign(tau * o_var + (1.0 - tau) * t_var)