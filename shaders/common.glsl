// Declarations shared by every runq Vulkan kernel.
//
// Model dimensions and the activation memory layout are specialization constants;
// their ids must match enum VkqSpec in vulkan_backend.h. Activations live in one
// buffer that is viewed both as uint (quantized data) and float; every region is
// described by a base offset and a per-token stride (in 32-bit words).

layout(constant_id = 0) const uint DIM = 1u;
layout(constant_id = 1) const uint HIDDEN = 1u;
layout(constant_id = 2) const uint NH = 1u;
layout(constant_id = 3) const uint NKV = 1u;
layout(constant_id = 4) const uint HD = 1u;
layout(constant_id = 5) const uint ROPE_DIM = 2u;
layout(constant_id = 6) const uint SEQ = 1u;
layout(constant_id = 7) const uint GS = 64u;
layout(constant_id = 8) const uint KEYH = 1u;
layout(constant_id = 9) const uint VALH = 1u;
layout(constant_id = 10) const uint KEYD = 1u;
layout(constant_id = 11) const uint VALD = 1u;
layout(constant_id = 12) const uint CONVK = 4u;
layout(constant_id = 13) const uint ZC = 0u;
layout(constant_id = 14) const float ATT_SCALE = 1.0;
layout(constant_id = 15) const uint QW = 1u; // words of int8 data in a quantized region; scales follow

layout(constant_id = 16) const uint X_B = 0u;
layout(constant_id = 17) const uint X_S = 0u;
layout(constant_id = 18) const uint XB_B = 0u;
layout(constant_id = 19) const uint XB_S = 0u;
layout(constant_id = 20) const uint HB_B = 0u;
layout(constant_id = 21) const uint HB_S = 0u;
layout(constant_id = 22) const uint HB2_B = 0u;
layout(constant_id = 23) const uint HB2_S = 0u;
layout(constant_id = 24) const uint XQ_B = 0u;
layout(constant_id = 25) const uint XQ_S = 0u;
layout(constant_id = 26) const uint HQ_B = 0u;
layout(constant_id = 27) const uint HQ_S = 0u;
layout(constant_id = 28) const uint QRAW_B = 0u;
layout(constant_id = 29) const uint QRAW_S = 0u;
layout(constant_id = 30) const uint QN_B = 0u;
layout(constant_id = 31) const uint QN_S = 0u;
layout(constant_id = 32) const uint KF_B = 0u;
layout(constant_id = 33) const uint KF_S = 0u;
layout(constant_id = 34) const uint V_B = 0u;
layout(constant_id = 35) const uint V_S = 0u;
layout(constant_id = 36) const uint LQKV_B = 0u;
layout(constant_id = 37) const uint LQKV_S = 0u;
layout(constant_id = 38) const uint LZ_B = 0u;
layout(constant_id = 39) const uint LZ_S = 0u;
layout(constant_id = 40) const uint LB_B = 0u;
layout(constant_id = 41) const uint LB_S = 0u;
layout(constant_id = 42) const uint LA_B = 0u;
layout(constant_id = 43) const uint LA_S = 0u;
layout(constant_id = 44) const uint LOG_B = 0u;

// offsets (in floats) into the parameter buffer
layout(constant_id = 45) const uint P_ATT = 0u;
layout(constant_id = 46) const uint P_FFN = 0u;
layout(constant_id = 47) const uint P_FINAL = 0u;
layout(constant_id = 48) const uint P_QNORM = 0u;
layout(constant_id = 49) const uint P_KNORM = 0u;
layout(constant_id = 50) const uint P_ALOG = 0u;
layout(constant_id = 51) const uint P_DTB = 0u;
layout(constant_id = 52) const uint P_LNORM = 0u;
layout(constant_id = 53) const uint P_COS = 0u;
layout(constant_id = 54) const uint P_SIN = 0u;
layout(constant_id = 55) const uint LREC_B = 0u; // recurrent state offset inside the linear-state buffer

const uint KVDIM = NKV * HD;
const uint KEY_DIM = KEYH * KEYD;
const uint CONV_DIM = 2u * KEY_DIM + VALH * VALD;

layout(std430, set = 0, binding = 0) buffer ActU { uint au[]; };
layout(std430, set = 0, binding = 1) buffer ActF { float af[]; };
layout(std430, set = 0, binding = 2) buffer KeyCache { float kc[]; };
layout(std430, set = 0, binding = 3) buffer ValueCache { float vc[]; };
layout(std430, set = 0, binding = 4) buffer LinearState { float lin[]; };
layout(std430, set = 0, binding = 5) buffer Scores { float att[]; };
layout(std430, set = 0, binding = 6) readonly buffer Params { float par[]; };

layout(push_constant) uniform Push { uint p[16]; } pc;

float sigmoidf(float x) { return 1.0 / (1.0 + exp(-x)); }
float siluf(float x) { return x * sigmoidf(x); }
