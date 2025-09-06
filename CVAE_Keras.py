import numpy as np
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.layers import concatenate as concat
from tensorflow.keras import backend as K  # 文件顶部确保有这行
from tensorflow.keras.utils import unpack_x_y_sample_weight
from tqdm import tqdm
      
def normalize(x, mn, mx):
    return (x-mn)/(mx-mn)

def denormalize(x, mn, mx):
    return x * (mx-mn) + mn
    
def log_normal_pdf(sample, mean, logvar, raxis=1):
    log2pi = tf.math.log(2. * np.pi)
    return tf.reduce_sum(-.5 * ((sample - mean) ** 2. * tf.exp(-logvar) + logvar + log2pi),
        axis=raxis)
        
# class Normalize(layers.Layer):
#     def __init__(self, mn=0, mx=1):
#         super(Normalize, self).__init__()
#         self.mn = self.add_weight(initializer=tf.keras.initializers.Constant(value=mn), name="norm_mn", trainable=False)
#         self.mx = self.add_weight(initializer=tf.keras.initializers.Constant(value=mx), name="norm_mx", trainable=False)
    
#     def call(self, inputs):
#         num = tf.subtract(inputs, self.mn)
#         denum = tf.subtract(self.mx, self.mn)
#         return tf.divide(num, denum)
    
# class Denormalize(layers.Layer):
#     def __init__(self, mn=0, mx=1):
#         super(Denormalize, self).__init__()
#         self.mn = self.add_weight(initializer=tf.keras.initializers.Constant(value=mn), name="denorm_mn", trainable=False)
#         self.mx = self.add_weight(initializer=tf.keras.initializers.Constant(value=mx), name="denorm_mx", trainable=False)
    
#     def call(self, inputs):
#         el1 = tf.subtract(self.mx, self.mn)
#         el2 = tf.multiply(inputs, el1)
#         return tf.add(el2, self.mn)

      
# class Normalize(layers.Layer):
#     def __init__(self, mn=[0], mx=[1], channel_nb=1):
#         super(Normalize, self).__init__()
#         # mn_init = tf.random_normal_initializer()
#         self.mn = tf.reshape(tf.Variable(initial_value=mn, dtype="float64", trainable=False), shape=(1, channel_nb))
#         # mx_init = tf.random_normal_initializer()
#         self.mx = tf.reshape(tf.Variable(initial_value=mx, dtype="float64", trainable=False), shape=(1, channel_nb))
    
#     def call(self, inputs):
#         num = tf.subtract(inputs, self.mn)
#         denum = tf.subtract(self.mx, self.mn)
#         return tf.divide(num, denum)

class Normalize(layers.Layer):
    def __init__(self, mn, mx, eps=1e-8, **kwargs):
        super().__init__(**kwargs)
        self.eps = eps
        # 先转成 float32 的 numpy，后面在 build() 里根据输入形状再 reshape
        self._mn_np = np.asarray(mn, dtype=np.float32)
        self._mx_np = np.asarray(mx, dtype=np.float32)

    def build(self, input_shape):
        # 期望输入: (batch, seg, ch)
        seg = int(input_shape[1])
        ch  = int(input_shape[2])

        mn = self._mn_np
        mx = self._mx_np
        # 几种常见形状的自适应：
        # 如果是 (ch,)
        if mn.ndim == 1 and mn.shape[0] == ch:
            mn = mn[None, None, :]
            mx = mx[None, None, :]
        # 如果是 (seg, ch)
        elif mn.ndim == 2 and mn.shape == (seg, ch):
            mn = mn[None, :, :]
            mx = mx[None, :, :]
        # 如果已经是 (1, seg, ch) 则不变；其余情况可在此处加断言/reshape 规则

        # 存成不可训练常量（和输入 dtype 对齐）
        self.mn = tf.constant(mn, dtype=self.dtype, name="mn")
        self.mx = tf.constant(mx, dtype=self.dtype, name="mx")
        super().build(input_shape)

    def call(self, inputs):
        x = tf.cast(inputs, self.dtype)                       # x: float32
        den = tf.maximum(self.mx - self.mn,
                         tf.constant(self.eps, dtype=self.dtype))
        return (x - self.mn) / den

    def compute_output_shape(self, input_shape):
        return input_shape

# class Denormalize(layers.Layer):
#     def __init__(self, mn=[0], mx=[1], channel_nb=1):
#         super(Denormalize, self).__init__()
#         # mn_init = tf.random_normal_initializer()
#         self.mn = tf.reshape(tf.Variable(initial_value=mn, dtype="float64", trainable=False), shape=(1, channel_nb))
#         # mx_init = tf.random_normal_initializer()
#         self.mx = tf.reshape(tf.Variable(initial_value=mx, dtype="float64", trainable=False), shape=(1, channel_nb))
    
#     def call(self, inputs):
#         el1 = tf.subtract(self.mx, self.mn)
#         el2 = tf.multiply(inputs, el1)
#         return tf.add(el2, self.mn)

# class Denormalize(layers.Layer):
#     def __init__(self, mn, mx, **kwargs):
#         super().__init__(**kwargs)
#         self._mn_np = np.asarray(mn, dtype=np.float32)
#         self._mx_np = np.asarray(mx, dtype=np.float32)

#     def build(self, input_shape):
#         seg = int(input_shape[1]); ch = int(input_shape[2])
#         mn, mx = self._mn_np, self._mx_np
#         if mn.ndim == 1 and mn.shape[0] == ch:
#             mn = mn[None, None, :]; mx = mx[None, None, :]
#         elif mn.ndim == 2 and mn.shape == (seg, ch):
#             mn = mn[None, :, :];    mx = mx[None, :, :]
#         self.mn = tf.constant(mn, dtype=self.dtype, name="mn")
#         self.mx = tf.constant(mx, dtype=self.dtype, name="mx")
#         super().build(input_shape)

#     def call(self, inputs):
#         x = tf.cast(inputs, self.dtype)
#         return x * (self.mx - self.mn) + self.mn
class Denormalize(layers.Layer):
    def __init__(self, mn, mx, **kwargs):
        super().__init__(**kwargs)
        self._mn_np = np.asarray(mn, dtype=np.float32)
        self._mx_np = np.asarray(mx, dtype=np.float32)

    def build(self, input_shape):
        seg = int(input_shape[1]); ch = int(input_shape[2])
        mn, mx = self._mn_np, self._mx_np
        if mn.ndim == 1 and mn.shape[0] == ch:
            mn = mn[None, None, :]; mx = mx[None, None, :]
        elif mn.ndim == 2 and mn.shape == (seg, ch):
            mn = mn[None, :, :];    mx = mx[None, :, :]
        self.mn = tf.constant(mn, dtype=self.dtype, name="mn")
        self.mx = tf.constant(mx, dtype=self.dtype, name="mx")
        super().build(input_shape)

    def call(self, inputs):
        x = tf.cast(inputs, self.dtype)
        return x * (self.mx - self.mn) + self.mn



class Sampling(layers.Layer):
    """
    Uses (z_mean, z_log_var) to sample z, the vector encoding a digit.
    """

    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.keras.backend.random_normal(shape=(batch, dim), seed=0)
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon
  

        
    
#%% VAE

class VAE(keras.Model):
    
    def __init__(self, encoder, decoder, seg_size, **kwargs):
        super(VAE, self).__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.seg_size = seg_size
        
    # def train_step(self, data):
    #     with tf.GradientTape() as tape:
    #         x_normal, z_mean, z_log_var, z_conditional = self.encoder(data)
    #         reconstruction_normal, reconstruction = self.decoder(z_conditional)
    #         reconstruction_loss = tf.reduce_sum(
    #             keras.losses.binary_crossentropy(x_normal, reconstruction_normal)
    #         )
    #         # reconstruction_loss *= 1 * self.seg_size
    #         kl_loss = -1 - z_log_var + tf.square(z_mean) + tf.exp(z_log_var)
    #         kl_loss = tf.reduce_mean(kl_loss)
    #         kl_loss *= 0.5
    #         total_loss = reconstruction_loss + kl_loss
    #     grads = tape.gradient(total_loss, self.trainable_weights)
    #     self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
    #     return {
    #         "loss": total_loss,
    #         "reconstruction_loss": reconstruction_loss,
    #         "kl_loss": kl_loss,
    #     }
    # def train_step(self, data):
    #     # data 现在是 [x_batch, y_batch]
    #     x_batch, y_batch = data
    #     with tf.GradientTape() as tape:
    #         x_normal, z_mean, z_log_var, z_cond = self.encoder([x_batch, y_batch])
    #         recon_normal, recon = self.decoder(z_cond)
    #         # BCE 仅在 recon_normal∈[0,1] 时合理；否则建议换 MSE
    #         reconstruction_loss = tf.reduce_sum(
    #             keras.losses.binary_crossentropy(x_normal, recon_normal)
    #         )
    #         kl_loss = -1 - z_log_var + tf.square(z_mean) + tf.exp(z_log_var)
    #         kl_loss = tf.reduce_mean(kl_loss) * 0.5
    #         total_loss = reconstruction_loss + kl_loss
    #     grads = tape.gradient(total_loss, self.trainable_weights)
    #     self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
    #     return {"loss": total_loss, "reconstruction_loss": reconstruction_loss, "kl_loss": kl_loss}
    def train_step(self, data):
        # 通用解包：支持 fit([x, y])、fit((x, y))、fit(x=(x,y), y=None) 等等
        x, y, _ = unpack_x_y_sample_weight(data)
        if y is None:
            if isinstance(x, (list, tuple)) and len(x) == 2:
                x_batch, y_batch = x
            else:
                raise ValueError("Expect two inputs [data, labels], got unexpected structure.")
        else:
            x_batch, y_batch = x, y

        # with tf.GradientTape() as tape:
        #     x_normal, z_mean, z_log_var, z_cond = self.encoder([x_batch, y_batch])
        #     recon_normal, recon = self.decoder(z_cond)
        #     # recon_normal 需在 [0,1]，否则把这句换成 MSE
        #     # reconstruction_loss = tf.reduce_sum(
        #     #     keras.losses.binary_crossentropy(x_normal, recon_normal)
        #     # )
        #     # kl_loss = -1 - z_log_var + tf.square(z_mean) + tf.exp(z_log_var)
        #     # kl_loss = tf.reduce_mean(kl_loss) * 0.5
        #     # total_loss = reconstruction_loss + kl_loss
        #     bce = keras.losses.binary_crossentropy(x_normal, recon_normal)    # (B, T, C)
        #     recon_per_sample = tf.reduce_sum(bce, axis=(1, 2))                # (B,)

        #     kl_per_sample = 0.5 * tf.reduce_sum(
        #         tf.square(z_mean) + tf.exp(z_log_var) - 1. - z_log_var, axis=1
        #     )  # (B,)

        #     total_loss = tf.reduce_mean(recon_per_sample + kl_per_sample)
        #     reconstruction_loss = tf.reduce_mean(recon_per_sample)
        #     kl_loss = tf.reduce_mean(kl_per_sample)
        with tf.GradientTape() as tape:
            x_normal, z_mean, z_log_var, z_cond = self.encoder([x_batch, y_batch])
            recon_normal, recon = self.decoder(z_cond)

            # 自适应归约：除 batch 维外全部相加
            bce = keras.losses.binary_crossentropy(x_normal, recon_normal)  # (B,T,C) 或 (B,T)
            sum_axes = tf.range(1, tf.rank(bce))
            recon_per_sample = tf.reduce_sum(bce, axis=sum_axes)            # (B,)

            kl_per_sample = 0.5 * tf.reduce_sum(
                tf.square(z_mean) + tf.exp(z_log_var) - 1. - z_log_var, axis=1
            )  # (B,)

            total_loss = tf.reduce_mean(recon_per_sample + kl_per_sample)
            reconstruction_loss = tf.reduce_mean(recon_per_sample)
            kl_loss = tf.reduce_mean(kl_per_sample)


        grads = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        return {"loss": total_loss,
                "reconstruction_loss": reconstruction_loss,
                "kl_loss": kl_loss}

    def call(self, inputs, training=False):
        x_batch, y_batch = inputs
        x_normal, z_mean, z_log_var, z_cond = self.encoder([x_batch, y_batch], training=training)
        recon_normal, recon = self.decoder(z_cond, training=training)
        return recon_normal, recon
    
class CVAE_model():
    def __init__(self, latent_dim, seg_size, channel_nb, class_nb, min_train, max_train,
                 arch='1', show_summary=False):
        self.seg_size = seg_size
        self.channel_nb = channel_nb
        self.class_nb = class_nb
        self.arch = arch
        self.latent_dim = latent_dim
        self.min_train = min_train
        self.max_train = max_train
        # if arch=='FCN':
        #     #Encoder            
        #     X_layer = keras.Input(shape=(self.seg_size*self.channel_nb,))
        #     normalized_X = tf.reshape(Normalize(min_train, max_train)(X_layer), ((-1, self.seg_size, self.channel_nb)))
        #     label_layer = keras.Input(shape=(self.class_nb,))
        #     encoder_inputs = concat([normalized_X, label_layer])
        #     x = layers.Dense(500, activation="relu", name='enc_dense1')(encoder_inputs)
        #     print(X_layer.shape, normalized_X.shape)
        #     x = layers.Dense(250, activation="relu", name='enc_dense2')(x)
        #     z_mean = layers.Dense(latent_dim, name="z_mean")(x)
        #     z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)
        #     z = Sampling()([z_mean, z_log_var])
        #     z_conditional = concat([z, label_layer])
        #     print(X_layer.shape, normalized_X.shape)
        #     self.encoder = keras.Model([X_layer, label_layer], [normalized_X, z_mean, z_log_var, z_conditional], name="encoder")
        #     #Decoder
        #     latent_inputs = keras.Input(shape=(latent_dim+self.class_nb,))
        #     x = layers.Dense(250, activation="relu", name='dec_dense1')(latent_inputs)
        #     x = layers.Dense(500, activation="relu", name='dec_dense2')(x)
        #     decoder_outputs = layers.Dense(self.seg_size*self.channel_nb, activation="relu", name='dec_output')(x)
        #     denormalized_output = Denormalize(min_train, max_train)(decoder_outputs)
        #     self.decoder = keras.Model(latent_inputs, [decoder_outputs, denormalized_output], name="decoder")
        #     self.vae = VAE(self.encoder, self.decoder, self.seg_size)
        #     if show_summary:
        #         self.encoder.summary()
        #         self.decoder.summary()
        if arch=='FCN':
            # Encoder（FCN）— 直接接受 3D 输入
            X_layer     = keras.Input(shape=(self.seg_size, self.channel_nb))
            label_layer = keras.Input(shape=(self.class_nb,))
            X_norm3     = Normalize(min_train, max_train, name='enc_normalize')(X_layer)
            x           = layers.Flatten(name='enc_flat')(X_norm3)
            x           = concat([x, label_layer])
            x           = layers.Dense(500, activation="relu", name='enc_dense1')(x)
            x           = layers.Dense(250, activation="relu", name='enc_dense2')(x)
            z_mean      = layers.Dense(latent_dim, name="z_mean")(x)
            z_log_var   = layers.Dense(latent_dim, name="z_log_var")(x)
            z           = Sampling()([z_mean, z_log_var])
            z_conditional = concat([z, label_layer])

            self.encoder = keras.Model([X_layer, label_layer],
                                    [X_norm3, z_mean, z_log_var, z_conditional],
                                    name="encoder")
            # # Encoder
            # X_layer = keras.Input(shape=(self.seg_size * self.channel_nb,))  # 扁平输入
            # X_3d    = layers.Reshape((self.seg_size, self.channel_nb), name='enc_reshape_to_3d')(X_layer)  # ✅ 先还原3D
            # X_norm3 = Normalize(min_train, max_train, name='enc_normalize')(X_3d)                           # ✅ 再Normalize
            # X_flat  = layers.Flatten(name='enc_flat')(X_norm3)                                              # ✅ 再flatten
            # label_layer = keras.Input(shape=(self.class_nb,))

            # encoder_inputs = concat([X_flat, label_layer])
            # x = layers.Dense(500, activation="relu", name='enc_dense1')(encoder_inputs)
            # x = layers.Dense(250, activation="relu", name='enc_dense2')(x)
            # z_mean    = layers.Dense(latent_dim, name="z_mean")(x)
            # z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)
            # z         = Sampling()([z_mean, z_log_var])
            # z_conditional = concat([z, label_layer])

            # # 返回 normalized_X 以便 likelihood 中用同一解包方式
            # self.encoder = keras.Model(
            #     [X_layer, label_layer],
            #     [X_norm3, z_mean, z_log_var, z_conditional],
            #     name="encoder"
            # )

            # Decoder
            latent_inputs = keras.Input(shape=(latent_dim + self.class_nb,))
            x = layers.Dense(250, activation="relu", name='dec_dense1')(latent_inputs)
            x = layers.Dense(500, activation="relu", name='dec_dense2')(x)
            # x = layers.Dense(self.seg_size * self.channel_nb, activation="relu", name='dec_output')(x)
            # 替换这行
            x = layers.Dense(self.seg_size * self.channel_nb, activation="sigmoid", name='dec_output')(x)
            Xhat_3d = layers.Reshape((self.seg_size, self.channel_nb), name='dec_reshape_to_3d')(x)        # ✅ 恢复3D再反归一化
            Xhat    = Denormalize(min_train, max_train, name='dec_denorm')(Xhat_3d)

            self.decoder = keras.Model(latent_inputs, [Xhat_3d, Xhat], name="decoder")
            self.vae = VAE(self.encoder, self.decoder, self.seg_size)
            if show_summary:
                self.encoder.summary()
                self.decoder.summary()
                
        # elif arch=='LSTM':
        #     #Encoder            
        #     X_layer = keras.Input(shape=(self.seg_size, self.channel_nb))
        #     label_layer = keras.Input(shape=(self.class_nb,))
        #     x = layers.LSTM(128, activation="relu", return_sequences=True, name='enc_lstm1')(X_layer)
        #     x = layers.LSTM(64,  activation="relu", return_sequences=False, name='enc_lstm2')(x)
        #     # x = layers.RepeatVector(self.seg_size, name='enc_rv2')(x)
        #     concat_layer = concat([x, label_layer])
        #     x = layers.Dense(100, activation="relu", name='enc_dense1')(concat_layer)
        #     z_mean = layers.Dense(latent_dim, name="z_mean")(x)
        #     z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)
        #     z = Sampling()([z_mean, z_log_var])
        #     z_conditional = concat([z, label_layer])
        #     self.encoder = keras.Model([X_layer, label_layer], [z_mean, z_log_var, z_conditional], name="encoder")
        elif arch=='LSTM':
            X_layer    = keras.Input(shape=(self.seg_size, self.channel_nb))
            label_layer= keras.Input(shape=(self.class_nb,))
            # （可选）归一化
            X_norm     = Normalize(min_train, max_train, name='enc_normalize')(X_layer)

            x = layers.LSTM(128, activation="relu", return_sequences=True,  name='enc_lstm1')(X_norm)
            x = layers.LSTM(64,  activation="relu", return_sequences=False, name='enc_lstm2')(x)
            h = concat([x, label_layer])
            x = layers.Dense(100, activation="relu", name='enc_dense1')(h)
            z_mean    = layers.Dense(latent_dim, name="z_mean")(x)
            z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)
            z         = Sampling()([z_mean, z_log_var])
            z_conditional = concat([z, label_layer])

            self.encoder = keras.Model([X_layer, label_layer], [X_norm, z_mean, z_log_var, z_conditional], name="encoder")
            # Decoder 按你原来的写法输出 3D，再必要时 Denormalize

            # #Decoder
            # latent_inputs = keras.Input(shape=(latent_dim+self.class_nb,))
            # x = layers.Dense(100, activation="relu", name='dec_dense1')(latent_inputs)
            # x = layers.RepeatVector(self.seg_size, name='dec_rv2')(x)
            # x =  layers.LSTM(64,  activation="relu", return_sequences=True, name='dec_lstm1')(x)
            # x =  layers.LSTM(128,  activation="relu", return_sequences=True, name='dec_lstm2')(x)
            # decoder_outputs = layers.TimeDistributed(layers.Dense(self.channel_nb), name='dec_output')(x)
            # self.decoder = keras.Model(latent_inputs, decoder_outputs, name="decoder")
            # self.vae = VAE(self.encoder, self.decoder, self.seg_size)
            latent_inputs = keras.Input(shape=(latent_dim+self.class_nb,))
            x = layers.Dense(100, activation="relu", name='dec_dense1')(latent_inputs)
            x = layers.RepeatVector(self.seg_size, name='dec_rv2')(x)
            x = layers.LSTM(64,  activation="relu", return_sequences=True, name='dec_lstm1')(x)
            x = layers.LSTM(128, activation="relu", return_sequences=True, name='dec_lstm2')(x)
            # Xhat_norm = layers.TimeDistributed(layers.Dense(self.channel_nb), name='dec_output')(x)
            Xhat_norm = layers.TimeDistributed(layers.Dense(self.channel_nb, activation="sigmoid"),name='dec_output')(x)
            Xhat      = Denormalize(min_train, max_train, name='dec_denorm')(Xhat_norm)
            self.decoder = keras.Model(latent_inputs, [Xhat_norm, Xhat], name="decoder")

            if show_summary:
                self.encoder.summary()
                self.decoder.summary()
                
                
        # elif arch=='CONV':
        #     #Encoder
        #     X_layer = keras.Input(shape=(self.seg_size, self.channel_nb))
        #     normalized_X = Normalize(min_train, max_train)(X_layer)
        #     # normalized_X = X_layer
        #     label_layer = keras.Input(shape=(self.class_nb,))
        #     x = layers.Conv1D(filters=16, kernel_size=2, activation="relu", strides=1, padding="same", name="enc_conv1")(normalized_X)
        #     x = layers.Conv1D(filters=32, kernel_size=3, activation="relu", strides=1, padding="same", name="enc_conv2")(x)
        #     l_size = 64
        #     # assert l_size <= seg_size, "l_size value too large for this data"
        #     x = layers.Conv1D(filters=l_size, kernel_size=2, activation="relu", strides=1, padding="same", name="enc_conv3")(x)
        #     x = layers.Flatten(name="enc_flat")(x)
        #     concat_layer = concat([x, label_layer])
        #     x = layers.Dense(l_size, activation="relu", name="enc_dense")(concat_layer)
        #     z_mean = layers.Dense(latent_dim, name="z_mean")(x)
        #     z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)
        #     z = Sampling()([z_mean, z_log_var])
        #     z_conditional = concat([z, label_layer])
        #     self.encoder = keras.Model([X_layer, label_layer], [normalized_X, z_mean, z_log_var, z_conditional], name="encoder")
        #     #Decoder
        #     flat_tensor = self.encoder.get_layer("enc_flat").output
        #     flat_size   = int(K.int_shape(flat_tensor)[-1])   # 返回纯 int
        #     k_size = flat_size // l_size
        #     assert flat_size % l_size == 0, f"flat_size({flat_size}) % l_size({l_size}) != 0"
        #     # flat_size = self.encoder.get_layer("enc_flat").output_shape[1]
        #     # k_size = np.int(flat_size/l_size)
        #     latent_inputs = keras.Input(shape=(latent_dim+self.class_nb,))
        #     x = layers.Dense(k_size * l_size, activation="relu", name="dec_dense")(latent_inputs)
        #     x = layers.Reshape((k_size, l_size))(x)
        #     x = layers.Conv1DTranspose(filters=l_size, kernel_size=2, activation="relu", strides=1, padding="same", name="dec_conv1")(x)
        #     x = layers.Conv1DTranspose(filters=32, kernel_size=3, activation="relu", strides=1, padding="same", name="dec_conv2")(x)
        #     x = layers.Conv1DTranspose(filters=16, kernel_size=2, activation="relu", strides=1, padding="same", name="dec_conv3")(x)
        #     decoder_outputs = layers.Conv1DTranspose(filters=self.channel_nb, kernel_size=3, activation="sigmoid", padding="same", name="dec_output")(x)
        #     denormalized_output = Denormalize(min_train, max_train)(decoder_outputs)
        #     # denormalized_output =decoder_outputs
        #     self.decoder = keras.Model(latent_inputs, [decoder_outputs, denormalized_output], name="decoder")
        #     self.vae = VAE(self.encoder, self.decoder, self.seg_size)
        #     if show_summary:
        #         self.encoder.summary()
        #         self.decoder.summary()
        # else:
        #     raise ValueError("Architecture unknown")
        elif arch=='CONV':
            # ----- Encoder -----
            X_layer     = keras.Input(shape=(self.seg_size, self.channel_nb))
            label_layer = keras.Input(shape=(self.class_nb,))
            X_norm      = Normalize(min_train, max_train, name='enc_normalize')(X_layer)

            x = layers.Conv1D(16, 2, activation="relu", strides=1, padding="same", name="enc_conv1")(X_norm)
            x = layers.Conv1D(32, 3, activation="relu", strides=1, padding="same", name="enc_conv2")(x)
            l_size = 64
            x = layers.Conv1D(l_size, 2, activation="relu", strides=1, padding="same", name="enc_conv3")(x)
            x = layers.Flatten(name="enc_flat")(x)
            h = concat([x, label_layer])
            x = layers.Dense(l_size, activation="relu", name="enc_dense")(h)

            z_mean    = layers.Dense(latent_dim, name="z_mean")(x)
            z_log_var = layers.Dense(latent_dim, name="z_log_var")(x)
            z         = Sampling()([z_mean, z_log_var])
            z_cond    = concat([z, label_layer])

            self.encoder = keras.Model([X_layer, label_layer], [X_norm, z_mean, z_log_var, z_cond], name="encoder")

            # ----- Decoder -----
            flat_tensor = self.encoder.get_layer("enc_flat").output
            flat_size   = int(K.int_shape(flat_tensor)[-1])
            k_size      = flat_size // l_size
            assert flat_size % l_size == 0, f"flat_size({flat_size}) % l_size({l_size}) != 0"

            latent_inputs = keras.Input(shape=(latent_dim + self.class_nb,))
            x = layers.Dense(k_size * l_size, activation="relu", name="dec_dense")(latent_inputs)
            x = layers.Reshape((k_size, l_size))(x)
            x = layers.Conv1DTranspose(l_size, 2, activation="relu", strides=1, padding="same", name="dec_conv1")(x)
            x = layers.Conv1DTranspose(32,    3, activation="relu", strides=1, padding="same", name="dec_conv2")(x)
            x = layers.Conv1DTranspose(16,    2, activation="relu", strides=1, padding="same", name="dec_conv3")(x)
            Xhat_norm   = layers.Conv1DTranspose(self.channel_nb, 3, activation="sigmoid", padding="same", name="dec_output")(x)
            Xhat        = Denormalize(min_train, max_train, name='dec_denorm')(Xhat_norm)

            self.decoder = keras.Model(latent_inputs, [Xhat_norm, Xhat], name="decoder")
            self.vae = VAE(self.encoder, self.decoder, self.seg_size)

        
    def train(self, data, labels, checkpoint_path, epochs=300, batch_size=10,
              verbose=0, new_train=False):
        if not checkpoint_path.endswith(".weights.h5"):
            checkpoint_path = checkpoint_path + ".weights.h5"
        # if self.arch=='FCN_UV': data = data.reshape((-1, self.seg_size*self.channel_nb))

        # if self.arch=='FCN': data = data.reshape((-1, self.seg_size*self.channel_nb))
        
        # if not new_train:
        #     self.vae.load_weights(checkpoint_path)
        # else:
        #     self.vae.compile(optimizer=keras.optimizers.Adam(1e-4))
        #     self.vae.fit(data, labels, epochs=epochs, batch_size=batch_size, verbose=verbose)
        #     self.vae.save_weights(checkpoint_path)
        # if not new_train:
        #     self.vae.load_weights(checkpoint_path)
        # else:
        #     # self.vae.compile(optimizer=keras.optimizers.Adam(1e-4))
        #     # # 关键：把两路输入打包到 x，y 设 None
        #     # self.vae.fit([data, labels], epochs=epochs, batch_size=batch_size, verbose=verbose)
        #     # self.vae.save_weights(checkpoint_path)
        #     self.vae.compile(optimizer=keras.optimizers.Adam(1e-4))
        #     # —— 关键：暖机构建，确保 model.built=True —— 
        #     _ = self.vae([data[:1], labels[:1]], training=False)
        #     # 再正式训练
        #     self.vae.fit([data, labels], epochs=epochs, batch_size=batch_size, verbose=verbose)
        #     self.vae.save_weights(checkpoint_path)
        # CVAE_Keras.py 里 CVAE_model.train()
        if not new_train:
            _ = self.vae([data[:1], labels[:1]], training=False)  # 先 build
            self.vae.load_weights(checkpoint_path)
        else:
            self.vae.compile(optimizer=keras.optimizers.Adam(1e-4))
            _ = self.vae([data[:1], labels[:1]], training=False)  # 先 build 再训练
            
            # 优化数据加载：使用tf.data进行高效的数据管道
            train_dataset = tf.data.Dataset.from_tensor_slices((data, labels))
            train_dataset = train_dataset.batch(batch_size)
            train_dataset = train_dataset.prefetch(tf.data.AUTOTUNE)
            
            self.vae.fit(train_dataset, epochs=epochs, verbose=verbose)
            self.vae.save_weights(checkpoint_path)

    
    def predict(self, data, labels):

        # if self.arch=='FCN': data = data.reshape((-1, self.seg_size*self.channel_nb))

        _,_,_,encoded_data = self.encoder([data, labels])
        _,data_hat = self.decoder(encoded_data)
        return data_hat.numpy().reshape((-1, self.seg_size, self.channel_nb))
    
    # def likelihood(self, data, labels, mc_range=10):
    #     lls = []
    #     data = tf.data.Dataset.from_tensor_slices((data, labels)).batch(128)
    #     for x, y in tqdm(data):
    #         x_normal, z_mean, z_log_var, z_conditional = self.encoder([x, y])
    #         rl = np.zeros(len(x))
    #         for mc_i in range(mc_range):
    #             z = Sampling()([z_mean, z_log_var])
    #             z_conditional = concat([z, y])
    #             # reconstruction_normal, _ = self.decoder(z_conditional)
    #             # reconstruction_loss = tf.reduce_sum(
    #             #     keras.losses.binary_crossentropy(x_normal, reconstruction_normal)
    #             # )
    #             # rl = rl - reconstruction_loss
    #             reconstruction_normal, _ = self.decoder(z_conditional)
    #             bce = keras.losses.binary_crossentropy(x_normal, reconstruction_normal)
    #             per_sample = tf.reduce_sum(bce, axis=list(range(1, len(bce.shape))))
    #             rl = rl - per_sample.numpy()
    #         lls.extend(rl/mc_range)
    #     return np.array(lls)
    def likelihood(self, data, labels, mc_range=10):
        # 返回 "越大越好" 的 log-lik 估计（ELBO）
        # 优化数据加载：预取、缓存、并行处理
        ds = tf.data.Dataset.from_tensor_slices((data, labels))
        ds = ds.batch(256)  # 增大批次大小
        ds = ds.prefetch(tf.data.AUTOTUNE)  # 预取数据
        out = []
        # for x, y in tqdm(ds):
        #     x_norm, z_mean, z_log_var, _ = self.encoder([x, y])
        #     # KL：对潜变量维度求和，再对 batch 求均值（保持与重构项量纲匹配）
        #     kl = 0.5 * tf.reduce_sum(
        #         tf.square(z_mean) + tf.exp(z_log_var) - 1. - z_log_var, axis=1
        #     )  # shape: (batch,)
        #     # 重构的 MC 平均
        #     recon = 0.
        #     for _ in range(mc_range):
        #         z = Sampling()([z_mean, z_log_var])
        #         zc = concat([z, y])
        #         xhat_norm, _ = self.decoder(zc)
        #         # BCE：按时间和通道求和，得到每个样本的重构负对数似然
        #         bce = tf.reduce_sum(keras.losses.binary_crossentropy(x_norm, xhat_norm), axis=(1,2))
        #         recon += bce
        #     recon /= mc_range
        #     elbo = -(recon + kl)  # 越大越好
        #     out.append(elbo.numpy())
        for x, y in tqdm(ds):
            x_norm, z_mean, z_log_var, _ = self.encoder([x, y])
            kl = 0.5 * tf.reduce_sum(
                tf.square(z_mean) + tf.exp(z_log_var) - 1. - z_log_var, axis=1
            )  # (batch,)

            recon = 0.
            for _ in range(mc_range):
                z = Sampling()([z_mean, z_log_var])
                zc = concat([z, y])
                xhat_norm, _ = self.decoder(zc)

                bce = keras.losses.binary_crossentropy(x_norm, xhat_norm)
                sum_axes = tf.range(1, tf.rank(bce))
                nll = tf.reduce_sum(bce, axis=sum_axes)   # (batch,)
                recon += nll
            recon /= mc_range

            elbo = -(recon + kl)
            out.append(elbo.numpy())

        return np.concatenate(out, axis=0)

    
    
        
    def performance(self, X, Y, order=2):
        metric = lambda x,y: (1/len(x))*(np.sum((x-y)**2))
        print("Performance according to average MSE reconstruction metric: ", end='')
        l2_sum = 0
        for i in range(X.shape[0]):
            x = X[i:i+1]
            y = Y[i:i+1]
            x_hat = self.predict(x,y)
            l2_sum += metric(x[0], x_hat[0])
        perf = l2_sum/X.shape[0]
        print("{:.3f}".format(perf))
        return perf
      
    def normalized_performance(self, X, y, order=2):

        # if self.arch=='FCN': X = X.reshape((-1, self.seg_size*self.channel_nb))

        X_norm,_,_,encoded_data = self.encoder([X, y])
        Xhat_norm,_ = self.decoder(encoded_data)        
        Xhat_norm.numpy().reshape((-1, self.seg_size, self.channel_nb)) 
        metric = lambda x,y: (1/len(x))*(np.sum((x-y)**2))
        print("Performance according to average MSE reconstruction metric: ", end='')
        l2_sum = 0
        for i in range(Xhat_norm.shape[0]):
            x = X_norm[i:i+1]
            x_hat = Xhat_norm[i:i+1]
            l2_sum += metric(x[0], x_hat[0])
        perf = l2_sum/X.shape[0]
        print("{:.3f}".format(perf))
        return perf
        
