import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


class StandardHyperMixer(keras.Model):

    def __init__(self, n_agents: int, state_dim: int, mixing_hidden: int = 32):
        super().__init__()
        self.n_agents = n_agents
        self.mixing_hidden = mixing_hidden

        self.w1_net = layers.Dense(n_agents * mixing_hidden, name='w1')
        self.b1_net = layers.Dense(mixing_hidden, name='b1')
        self.w2_net = layers.Dense(mixing_hidden, name='w2')
        self.b2_net = layers.Dense(1, name='b2')

    def call(self, q_values, global_state, training=False):
        B = tf.shape(q_values)[0]

        w1 = tf.abs(self.w1_net(global_state))
        w1 = tf.reshape(w1, (B, self.n_agents, self.mixing_hidden))
        b1 = self.b1_net(global_state)
        q_exp = tf.expand_dims(q_values, 1)
        hidden = tf.keras.activations.elu(
            tf.squeeze(tf.matmul(q_exp, w1), 1) + b1
        )

        w2 = tf.abs(self.w2_net(global_state))
        w2 = tf.expand_dims(w2, -1)
        b2 = self.b2_net(global_state)
        hidden_exp = tf.expand_dims(hidden, 1)
        qtot = tf.squeeze(tf.matmul(hidden_exp, w2), 1) + b2

        weights = tf.ones((B, self.n_agents), dtype=tf.float32) / self.n_agents

        return qtot, weights


class RoleAwareAttentionMixer(keras.Model):

    URGENCY_IDX = [1, 3, 6]
    N_ROLES = 3

    def __init__(self, n_agents: int = 3, state_dim: int = 27,
                 embed_dim: int = 8, hidden_dim: int = 32,
                 role_indices: list = None):
        super().__init__()
        self.n_agents = n_agents
        self.hidden_dim = hidden_dim

        if role_indices is not None:
            self.role_indices = tf.constant(role_indices, dtype=tf.int32)
        else:
            self.role_indices = tf.constant(list(range(min(n_agents, self.N_ROLES))),
                                            dtype=tf.int32)

        self.state_encoder = layers.Dense(hidden_dim, activation='relu', name='state_enc')
        self.role_embedding = layers.Embedding(self.N_ROLES, embed_dim, name='role_emb')
        self.role_proj = layers.Dense(hidden_dim, name='role_proj')
        self.bias_hidden = layers.Dense(hidden_dim, activation='relu', name='bias_h')
        self.bias_out = layers.Dense(1, name='bias_out')

        self.log_lambda = tf.Variable(
            tf.math.log(0.1), trainable=True, dtype=tf.float32, name='log_lambda'
        )

    def call(self, q_values, global_state, training=False):
        B = tf.shape(q_values)[0]
        scale = tf.math.sqrt(tf.cast(self.hidden_dim, tf.float32))

        state_enc = self.state_encoder(global_state)

        role_emb = self.role_embedding(self.role_indices)
        role_emb = tf.tile(
            tf.expand_dims(role_emb, 0), [B, 1, 1]
        )
        role_queries = self.role_proj(role_emb)

        state_key = tf.tile(
            tf.expand_dims(state_enc, 1), [1, self.n_agents, 1]
        )
        attn_scores = tf.reduce_sum(
            role_queries * state_key, axis=-1
        ) / scale

        urgency_3 = tf.gather(global_state, self.URGENCY_IDX, axis=1)
        urgency_3 = tf.nn.softmax(urgency_3, axis=-1)
        urgency_per_agent = tf.gather(urgency_3, self.role_indices, axis=1)

        lam = tf.exp(self.log_lambda)
        combined = attn_scores + lam * urgency_per_agent

        weights = tf.nn.softmax(combined, axis=-1)

        weighted_q = tf.reduce_sum(
            weights * q_values, axis=-1, keepdims=True
        )
        bias = self.bias_out(self.bias_hidden(state_enc))
        qtot = weighted_q + bias

        return qtot, weights


class RoleAwareAttentionMixerV2(keras.Model):

    URGENCY_IDX = [1, 3, 6]
    N_ROLES = 3

    def __init__(self, n_agents: int = 3, state_dim: int = 27,
                 obs_dim: int = 16, embed_dim: int = 16,
                 hidden_dim: int = 64, mixing_hidden: int = 32,
                 role_indices: list = None):
        super().__init__()
        self.n_agents = n_agents
        self.hidden_dim = hidden_dim
        self.mixing_hidden = mixing_hidden
        self.obs_dim = obs_dim

        if role_indices is not None:
            self.role_indices = tf.constant(role_indices, dtype=tf.int32)
        else:
            self.role_indices = tf.constant(list(range(min(n_agents, self.N_ROLES))),
                                            dtype=tf.int32)

        self.state_encoder = layers.Dense(hidden_dim, activation='relu', name='state_enc')

        self.role_embedding = layers.Embedding(self.N_ROLES, embed_dim, name='role_emb')
        self.obs_encoder = layers.Dense(embed_dim, activation='relu', name='obs_enc')
        self.query_proj = layers.Dense(hidden_dim, name='query_proj')

        self.urgency_mlp = keras.Sequential([
            layers.Dense(16, activation='relu', name='urgency_h'),
            layers.Dense(self.N_ROLES, name='urgency_out'),
        ])

        self.log_lambda = tf.Variable(
            tf.math.log(1.0), trainable=True, dtype=tf.float32, name='log_lambda'
        )

        self.w1_net = layers.Dense(n_agents * mixing_hidden, name='hyper_w1')
        self.b1_net = layers.Dense(mixing_hidden, name='hyper_b1')
        self.w2_net = layers.Dense(mixing_hidden, name='hyper_w2')
        self.bias_hidden = layers.Dense(mixing_hidden, activation='relu', name='hyper_bh')
        self.bias_out = layers.Dense(1, name='hyper_bout')

    def call(self, q_values, global_state, agent_obs=None, training=False):
        B = tf.shape(q_values)[0]
        scale = tf.math.sqrt(tf.cast(self.hidden_dim, tf.float32))

        state_enc = self.state_encoder(global_state)

        role_emb = self.role_embedding(self.role_indices)
        role_emb = tf.tile(tf.expand_dims(role_emb, 0), [B, 1, 1])

        if agent_obs is not None:
            obs_enc = self.obs_encoder(agent_obs)
            query_input = tf.concat([role_emb, obs_enc], axis=-1)
        else:
            query_input = role_emb
        role_queries = self.query_proj(query_input)

        state_key = tf.tile(tf.expand_dims(state_enc, 1),
                            [1, self.n_agents, 1])
        attn_scores = tf.reduce_sum(
            role_queries * state_key, axis=-1) / scale

        urgency_per_role = self.urgency_mlp(global_state)
        urgency_per_agent = tf.gather(urgency_per_role,
                                       self.role_indices, axis=1)

        lam = tf.exp(self.log_lambda)
        combined = attn_scores + lam * urgency_per_agent

        weights = tf.nn.softmax(combined, axis=-1)

        n_agents_f = tf.cast(self.n_agents, tf.float32)
        weights_scaled = weights * n_agents_f

        w1 = tf.abs(self.w1_net(global_state))
        w1 = tf.reshape(w1, (B, self.n_agents, self.mixing_hidden))
        w1 = w1 * tf.expand_dims(weights_scaled, -1)
        b1 = self.b1_net(global_state)

        q_exp = tf.expand_dims(q_values, 1)
        hidden = tf.keras.activations.elu(
            tf.squeeze(tf.matmul(q_exp, w1), 1) + b1
        )

        w2 = tf.abs(self.w2_net(global_state))
        w2 = tf.expand_dims(w2, -1)
        bias = self.bias_out(self.bias_hidden(state_enc))
        hidden_exp = tf.expand_dims(hidden, 1)
        qtot = tf.squeeze(tf.matmul(hidden_exp, w2), 1) + bias

        return qtot, weights
