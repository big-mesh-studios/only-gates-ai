#include "cnf_gan.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

struct CnfGan {
  int pixels;
  int latent;
  int classes;
  int noise;
  int hidden;
  int clauses;
  int literals;
  int inputs;

  int codebook_size;
  int code_dim;

  int and_form;
  float and_blend;

  float tau_sel;
  float tau_sign;

  float *gen_w1;
  float *gen_b1;
  float *gen_w2;
  float *gen_b2;
  float *gen_w3;
  float *gen_b3;

  /* Optional codebook for VQ mode (codebook_size * code_dim). NULL in dense mode. */
  float *codebook;

  /* Decoder coefficients folded from sel/sign and the evaluation temperatures:
   *   effective = a + b * u
   * so the inner loop is one multiply-add per literal. */
  float *a;
  float *b;

  float *gen_in;
  float *hidden1;
  float *hidden2;
  float *logits;
  float *u;
  float *out;

  /* Softmax scratch for codebook sampling. */
  float *probs;
};

static float sigmoidf_stable(float x) {
  if (x >= 0.0f) {
    float e = expf(-x);
    return 1.0f / (1.0f + e);
  }
  float e = expf(x);
  return e / (1.0f + e);
}

static uint32_t xorshift32(uint32_t *state) {
  uint32_t x = *state;
  x ^= x << 13;
  x ^= x >> 17;
  x ^= x << 5;
  *state = x ? x : 0x9e3779b9u;
  return *state;
}

static float random_uniform(uint32_t *state) {
  return (float)(xorshift32(state) >> 8) * (1.0f / 16777216.0f);
}

static float random_normal(uint32_t *state) {
  float u1 = random_uniform(state);
  float u2 = random_uniform(state);
  if (u1 < 1e-7f) {
    u1 = 1e-7f;
  }
  return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}

static int multiply_lengths(int a, int b) {
  if (a <= 0 || b <= 0) {
    return 0;
  }
  long long value = (long long)a * (long long)b;
  if (value > 2147483647LL) {
    return 0;
  }
  return (int)value;
}

static float *copy_floats(const float *source, int length) {
  if (!source || length <= 0) {
    return NULL;
  }
  float *target = (float *)malloc((size_t)length * sizeof(float));
  if (!target) {
    return NULL;
  }
  memcpy(target, source, (size_t)length * sizeof(float));
  return target;
}

static void linear(const float *weights, const float *bias, const float *input,
                   float *output, int out_length, int in_length) {
  for (int o = 0; o < out_length; o++) {
    const float *row = weights + (size_t)o * (size_t)in_length;
    float sum = bias ? bias[o] : 0.0f;
    for (int i = 0; i < in_length; i++) {
      sum += row[i] * input[i];
    }
    output[o] = sum;
  }
}

CnfGan *cnf_gan_create(int pixels, int latent, int classes, int noise,
                       int hidden, int clauses, int literals, int inputs,
                       int codebook_size, int code_dim,
                       int and_form, float and_blend,
                       float tau_sel, float tau_sign, const float *weights) {
  if (!weights || pixels <= 0 || latent <= 0 || classes <= 0 || noise <= 0 ||
      hidden <= 0 || clauses <= 0 || literals <= 0 || inputs <= 0) {
    return NULL;
  }
  if (tau_sel <= 0.0f || tau_sign <= 0.0f) {
    return NULL;
  }
  int vq = codebook_size > 0;
  int gen_out = vq ? codebook_size : latent;
  int gen_input = noise + classes;
  int gen_w1_len = multiply_lengths(hidden, gen_input);
  int gen_w2_len = multiply_lengths(hidden, hidden);
  int gen_w3_len = multiply_lengths(gen_out, hidden);
  int coefficient_len = 0;
  int decision_len = multiply_lengths(pixels, clauses);
  if (decision_len > 0) {
    coefficient_len = multiply_lengths(decision_len, inputs);
  }
  int codebook_len = vq ? multiply_lengths(codebook_size, code_dim) : 0;
  if (gen_w1_len <= 0 || gen_w2_len <= 0 || gen_w3_len <= 0 ||
      coefficient_len <= 0) {
    return NULL;
  }
  if (vq && codebook_len <= 0) {
    return NULL;
  }

  CnfGan *model = (CnfGan *)calloc(1, sizeof(CnfGan));
  if (!model) {
    return NULL;
  }
  model->pixels = pixels;
  model->latent = latent;
  model->classes = classes;
  model->noise = noise;
  model->hidden = hidden;
  model->clauses = clauses;
  model->literals = literals;
  model->inputs = inputs;
  model->codebook_size = codebook_size;
  model->code_dim = vq ? code_dim : latent;
  model->and_form = and_form;
  model->and_blend = and_blend;
  model->tau_sel = tau_sel;
  model->tau_sign = tau_sign;

  const float *cursor = weights;
  model->gen_w1 = copy_floats(cursor, gen_w1_len);
  cursor += gen_w1_len;
  model->gen_b1 = copy_floats(cursor, hidden);
  cursor += hidden;
  model->gen_w2 = copy_floats(cursor, gen_w2_len);
  cursor += gen_w2_len;
  model->gen_b2 = copy_floats(cursor, hidden);
  cursor += hidden;
  model->gen_w3 = copy_floats(cursor, gen_w3_len);
  cursor += gen_w3_len;
  model->gen_b3 = copy_floats(cursor, gen_out);
  cursor += gen_out;

  if (vq) {
    model->codebook = copy_floats(cursor, codebook_len);
    cursor += codebook_len;
    model->probs = (float *)malloc((size_t)codebook_size * sizeof(float));
  }

  const float *sel = cursor;
  const float *sign = sel + coefficient_len;

  model->a = (float *)malloc((size_t)coefficient_len * sizeof(float));
  model->b = (float *)malloc((size_t)coefficient_len * sizeof(float));
  model->gen_in = (float *)malloc((size_t)(noise + classes) * sizeof(float));
  model->hidden1 = (float *)malloc((size_t)hidden * sizeof(float));
  model->hidden2 = (float *)malloc((size_t)hidden * sizeof(float));
  model->logits = (float *)malloc((size_t)gen_out * sizeof(float));
  model->u = (float *)malloc((size_t)inputs * sizeof(float));
  model->out = (float *)malloc((size_t)pixels * sizeof(float));

  if (!model->gen_w1 || !model->gen_b1 || !model->gen_w2 || !model->gen_b2 ||
      !model->gen_w3 || !model->gen_b3 || !model->a || !model->b ||
      !model->gen_in || !model->hidden1 || !model->hidden2 || !model->logits ||
      !model->u || !model->out) {
    cnf_gan_destroy(model);
    return NULL;
  }
  if (vq && (!model->codebook || !model->probs)) {
    cnf_gan_destroy(model);
    return NULL;
  }

  for (int i = 0; i < coefficient_len; i++) {
    float gate = sigmoidf_stable(sel[i] / tau_sel);
    float literal = sigmoidf_stable(sign[i] / tau_sign);
    model->a[i] = gate * literal;
    model->b[i] = gate * (1.0f - 2.0f * literal);
  }
  return model;
}

void cnf_gan_destroy(CnfGan *model) {
  if (!model) {
    return;
  }
  free(model->gen_w1);
  free(model->gen_b1);
  free(model->gen_w2);
  free(model->gen_b2);
  free(model->gen_w3);
  free(model->gen_b3);
  free(model->codebook);
  free(model->a);
  free(model->b);
  free(model->gen_in);
  free(model->hidden1);
  free(model->hidden2);
  free(model->logits);
  free(model->u);
  free(model->out);
  free(model->probs);
  free(model);
}

int cnf_gan_generate(CnfGan *model, int class_id, uint32_t seed) {
  if (!model || class_id < 0 || class_id >= model->classes) {
    return 0;
  }
  uint32_t rng = seed ? seed : 0x1234567u;

  int gen_input = model->noise + model->classes;
  for (int i = 0; i < model->noise; i++) {
    model->gen_in[i] = random_normal(&rng);
  }
  for (int i = 0; i < model->classes; i++) {
    model->gen_in[model->noise + i] = 0.0f;
  }
  model->gen_in[model->noise + class_id] = 1.0f;

  linear(model->gen_w1, model->gen_b1, model->gen_in, model->hidden1,
         model->hidden, gen_input);
  for (int i = 0; i < model->hidden; i++) {
    if (model->hidden1[i] < 0.0f) {
      model->hidden1[i] = 0.0f;
    }
  }
  linear(model->gen_w2, model->gen_b2, model->hidden1, model->hidden2,
         model->hidden, model->hidden);
  for (int i = 0; i < model->hidden; i++) {
    if (model->hidden2[i] < 0.0f) {
      model->hidden2[i] = 0.0f;
    }
  }
  linear(model->gen_w3, model->gen_b3, model->hidden2, model->logits,
         model->codebook_size > 0 ? model->codebook_size : model->latent,
         model->hidden);

  int vq = model->codebook_size > 0;
  if (vq) {
    /* Softmax over codebook entries. */
    int k = model->codebook_size;
    float maxv = model->logits[0];
    for (int i = 1; i < k; i++) {
      if (model->logits[i] > maxv) {
        maxv = model->logits[i];
      }
    }
    float sum = 0.0f;
    for (int i = 0; i < k; i++) {
      model->probs[i] = expf(model->logits[i] - maxv);
      sum += model->probs[i];
    }
    for (int i = 0; i < k; i++) {
      model->probs[i] /= sum;
    }
    /* Sample an index. */
    float r = random_uniform(&rng);
    float cum = 0.0f;
    int idx = k - 1;
    for (int i = 0; i < k; i++) {
      cum += model->probs[i];
      if (r < cum) {
        idx = i;
        break;
      }
    }
    /* Look up the codebook vector. */
    const float *code = model->codebook + (size_t)idx * (size_t)model->code_dim;
    for (int i = 0; i < model->code_dim; i++) {
      model->u[i] = code[i];
    }
  } else {
    /* Dense latent: Bernoulli bits. */
    for (int i = 0; i < model->latent; i++) {
      model->u[i] = random_uniform(&rng) < sigmoidf_stable(model->logits[i])
                        ? 1.0f
                        : 0.0f;
    }
  }
  int code_dim = vq ? model->code_dim : model->latent;
  for (int i = 0; i < model->classes; i++) {
    model->u[code_dim + i] = 0.0f;
  }
  model->u[code_dim + class_id] = 1.0f;

  const int inputs = model->inputs;
  const int clauses = model->clauses;
  for (int p = 0; p < model->pixels; p++) {
    const float *a = model->a + (size_t)p * (size_t)clauses * (size_t)inputs;
    const float *b = model->b + (size_t)p * (size_t)clauses * (size_t)inputs;
    float clause_sum = 0.0f;
    float clause_prod = 1.0f;
    for (int c = 0; c < clauses; c++) {
      float product = 1.0f;
      for (int i = 0; i < inputs; i++) {
        float effective = a[i] + b[i] * model->u[i];
        product *= 1.0f - effective;
      }
      a += inputs;
      b += inputs;
      float clause = 1.0f - product;
      if (clause < 1e-6f) {
        clause = 1e-6f;
      }
      clause_sum += clause;
      clause_prod *= clause;
    }
    float result;
    if (model->and_form == 0) { /* geomean */
      result = powf(clause_prod, 1.0f / (float)clauses);
    } else if (model->and_form == 1) { /* product */
      result = clause_prod;
    } else if (model->and_form == 2) { /* product_mean */
      result = model->and_blend * clause_prod +
               (1.0f - model->and_blend) * (clause_sum / (float)clauses);
    } else { /* mean */
      result = clause_sum / (float)clauses;
    }
    if (result < 0.0f) result = 0.0f;
    if (result > 1.0f) result = 1.0f;
    model->out[p] = result;
  }
  return model->pixels;
}

const float *cnf_gan_output(const CnfGan *model) {
  return model ? model->out : NULL;
}

int cnf_gan_pixels(const CnfGan *model) {
  return model ? model->pixels : 0;
}
