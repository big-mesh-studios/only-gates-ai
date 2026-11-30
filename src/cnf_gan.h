#ifndef CNF_GAN_H
#define CNF_GAN_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Inference for the soft-CNF latent GAN demo.
 *
 * The model is a small MLP latent generator followed by a field of one soft
 * CNF per output pixel.  Weights arrive as one float32 buffer laid out as:
 *
 *   gen W1, gen b1, gen W2, gen b2, gen W3, gen b3,
 *   sel (pixels * m * inputs), sign (pixels * m * inputs)
 *
 * where every Linear weight is row-major with shape (out, in).  Dense
 * selection, product OR and geomean AND are baked into the decoder; the
 * soft formula output is a per-pixel probability.
 */
typedef struct CnfGan CnfGan;

/* and_form: 0=geomean, 1=product, 2=product_mean, 3=mean */
CnfGan *cnf_gan_create(int pixels, int latent, int classes, int noise,
                       int hidden, int clauses, int literals, int inputs,
                       int codebook_size, int code_dim,
                       int and_form, float and_blend,
                       float tau_sel, float tau_sign, const float *weights);

void cnf_gan_destroy(CnfGan *model);

/* Runs one generator sample and decodes it. Returns the pixel count, or 0 on
 * an invalid handle / class. The probabilities are available from
 * cnf_gan_output(). */
int cnf_gan_generate(CnfGan *model, int class_id, uint32_t seed);

const float *cnf_gan_output(const CnfGan *model);

int cnf_gan_pixels(const CnfGan *model);

#ifdef __cplusplus
}
#endif

#endif /* CNF_GAN_H */
