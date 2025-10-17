import tensorflow as tf 
import numpy as np 

# NEURAL PROBABILISTIC LANGUAGE MODEL

class NPLM(tf.Module):

    def __init__(self, fname, seed = 123456, trainable = True):
        with open(fname, encoding='utf-8') as f: 
            file_str = f.read()
        words = file_str.splitlines()
        words = [w.lower() for w in words]
        if trainable: 
            self.words = words
        else: 
            self.words = []
        self.chars = sorted(set(''.join(words)))
        self.chars = ['.'] + self.chars
        self.chars_len = len(self.chars)
        self.stoi = {ch:i for i, ch in enumerate(self.chars) } 
        self.itos = {i:ch for ch,i in self.stoi.items()}

        # model parameters 
        self.n_emb = 2
        self.n_context = 3
        self.n_w1 = 10
        tf.random.set_seed(seed)

        # model architecture
        self.C = tf.Variable(tf.random.normal([self.chars_len, self.n_emb]), name='C')
        self.w1 = tf.Variable(tf.random.normal([self.n_emb * self.n_context, self.n_w1]), name = 'w1')
        self.b1 = tf.Variable(tf.random.normal([self.n_w1]), name = 'b1')
        self.w2 = tf.Variable(tf.random.normal([self.n_w1, self.chars_len]), name = 'w2')
        self.b2 = tf.Variable(tf.random.normal([self.chars_len]), name = 'b2')
    
    def save(self, path):
        path += '_tf.npy'
        with open(path, 'wb') as f:
            np.save(f, self.C.numpy())
            np.save(f, self.w1.numpy())
            np.save(f, self.b1.numpy())
            np.save(f, self.w2.numpy())
            np.save(f, self.b2.numpy())

    def load(self, path):
        path += '_tf.npy'
        try:
            with open(path, 'rb') as f:
                self.C.assign(np.load(f))
                self.w1.assign(np.load(f))
                self.b1.assign(np.load(f))
                self.w2.assign(np.load(f))
                self.b2.assign(np.load(f))
            print("Model loaded")
        except FileNotFoundError:
            print("Load: model not found")

    # forward pass
    # x is a list of characters (length = n_context)
    def __call__(self, x):

        x = [self.stoi[ch] for ch in x ]
        emb = tf.gather(self.C, indices=x, axis=0)
        emb = tf.reshape(emb, shape=(1, -1), )
        y1 = tf.matmul(emb, self.w1) + self.b1
        y1 = tf.math.tanh(y1)
        y2 = tf.matmul(y1, self.w2) + self.b2
        y2 = tf.math.exp(y2)
        # imax = tf.math.argmax(y2, axis=1)
        # print(y2[0, imax[0]], tf.reduce_sum(y2, axis=1) )
        y2 = y2 / tf.reduce_sum(y2, axis = 1)

        return y2

        # ai generated code for reference
        # x = tf.convert_to_tensor(x)
        # x = tf.expand_dims(x, axis=0)
        # emb = tf.nn.embedding_lookup(self.C, x)
        # emb = tf.reshape(emb, [-1, self.n_emb * self.n_context])
        # h = tf.nn.tanh(tf.matmul(emb, self.w1) + self.b1)
        # h is short for hidden layer
        # logits = tf.matmul(h, self.w2) + self.b2
        # softmax
        # y = tf.nn.softmax(logits)

    def train(self):
        pass

    def generate(self):
        pass


m = NPLM('imiona_polskie.txt')
res = m(['.', 'k', 'r'])
print(res)

# zapis i odczyt modelu; m_2_3_100 oznacza n_emb=2, n_context=3, n_w1=100
# m.save('m_2_3_100')
# m.load('m_2_3_100')
# print(m.b2)

# rozklad normalny, srednia i odchylenie standardowe
# a = tf.random.normal((10,20), mean=10.0, stddev=3.0)
# print(a[0])
# print(tf.math.reduce_mean(a, axis = 1))
# print(tf.math.reduce_std(a, axis = 1))
