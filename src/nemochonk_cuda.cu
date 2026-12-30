// NemoChonk-Nano-95B-A7B-Preview ("nemochonk") CUDA device kernels (compute_86+: sm_86, sm_89, sm_120).
//
// All entry points use the `nc_` prefix (never `k_`) and plain scalar/pointer
// parameters so nvcc emits portable PTX without used_bytes_mask pragmas or
// internal-linkage symbol hashes. Arithmetic on the canonical MXFP4 x Q8 path,
// clamped-ReLU^2 (portable pm_exp_d tanh), and 8-lane reductions uses explicit
// IEEE-754 round-to-nearest intrinsics (__fmul_rn / __fadd_rn / __dadd_rn /
// __dmul_rn / __ddiv_rn) so moving experts between GDDR7 VRAM (exps_hot) and
// DDR5 system RAM (exps_warm) produces bit-identical output logits.

#include <stdint.h>

static __device__ __constant__ uint32_t c_nc_iq3xxs_grid[256] = {
    0x04040404u, 0x04040414u, 0x04040424u, 0x04040c0cu, 0x04040c1cu, 0x04040c3eu, 0x04041404u, 0x04041414u,
    0x04041c0cu, 0x04042414u, 0x04043e1cu, 0x04043e2cu, 0x040c040cu, 0x040c041cu, 0x040c0c04u, 0x040c0c14u,
    0x040c140cu, 0x040c142cu, 0x040c1c04u, 0x040c1c14u, 0x040c240cu, 0x040c2c24u, 0x040c3e04u, 0x04140404u,
    0x04140414u, 0x04140424u, 0x04140c0cu, 0x04141404u, 0x04141414u, 0x04141c0cu, 0x04141c1cu, 0x04141c3eu,
    0x04142c0cu, 0x04142c3eu, 0x04143e2cu, 0x041c040cu, 0x041c043eu, 0x041c0c04u, 0x041c0c14u, 0x041c142cu,
    0x041c3e04u, 0x04240c1cu, 0x04241c3eu, 0x04242424u, 0x04242c3eu, 0x04243e1cu, 0x04243e2cu, 0x042c040cu,
    0x042c043eu, 0x042c1c14u, 0x042c2c14u, 0x04341c2cu, 0x04343424u, 0x043e0c04u, 0x043e0c24u, 0x043e0c34u,
    0x043e241cu, 0x043e340cu, 0x0c04040cu, 0x0c04041cu, 0x0c040c04u, 0x0c040c14u, 0x0c04140cu, 0x0c04141cu,
    0x0c041c04u, 0x0c041c14u, 0x0c041c24u, 0x0c04243eu, 0x0c042c04u, 0x0c0c0404u, 0x0c0c0414u, 0x0c0c0c0cu,
    0x0c0c1404u, 0x0c0c1414u, 0x0c14040cu, 0x0c14041cu, 0x0c140c04u, 0x0c140c14u, 0x0c14140cu, 0x0c141c04u,
    0x0c143e14u, 0x0c1c0404u, 0x0c1c0414u, 0x0c1c1404u, 0x0c1c1c0cu, 0x0c1c2434u, 0x0c1c3434u, 0x0c24040cu,
    0x0c24042cu, 0x0c242c04u, 0x0c2c1404u, 0x0c2c1424u, 0x0c2c2434u, 0x0c2c3e0cu, 0x0c34042cu, 0x0c3e1414u,
    0x0c3e2404u, 0x14040404u, 0x14040414u, 0x14040c0cu, 0x14040c1cu, 0x14041404u, 0x14041414u, 0x14041434u,
    0x14041c0cu, 0x14042414u, 0x140c040cu, 0x140c041cu, 0x140c042cu, 0x140c0c04u, 0x140c0c14u, 0x140c140cu,
    0x140c1c04u, 0x140c341cu, 0x140c343eu, 0x140c3e04u, 0x14140404u, 0x14140414u, 0x14140c0cu, 0x14140c3eu,
    0x14141404u, 0x14141414u, 0x14141c3eu, 0x14142404u, 0x14142c2cu, 0x141c040cu, 0x141c0c04u, 0x141c0c24u,
    0x141c3e04u, 0x141c3e24u, 0x14241c2cu, 0x14242c1cu, 0x142c041cu, 0x142c143eu, 0x142c240cu, 0x142c3e24u,
    0x143e040cu, 0x143e041cu, 0x143e0c34u, 0x143e242cu, 0x1c04040cu, 0x1c040c04u, 0x1c040c14u, 0x1c04140cu,
    0x1c04141cu, 0x1c042c04u, 0x1c04342cu, 0x1c043e14u, 0x1c0c0404u, 0x1c0c0414u, 0x1c0c1404u, 0x1c0c1c0cu,
    0x1c0c2424u, 0x1c0c2434u, 0x1c14040cu, 0x1c14041cu, 0x1c140c04u, 0x1c14142cu, 0x1c142c14u, 0x1c143e14u,
    0x1c1c0c0cu, 0x1c1c1c1cu, 0x1c241c04u, 0x1c24243eu, 0x1c243e14u, 0x1c2c0404u, 0x1c2c0434u, 0x1c2c1414u,
    0x1c2c2c2cu, 0x1c340c24u, 0x1c341c34u, 0x1c34341cu, 0x1c3e1c1cu, 0x1c3e3404u, 0x24040424u, 0x24040c3eu,
    0x24041c2cu, 0x24041c3eu, 0x24042c1cu, 0x24042c3eu, 0x240c3e24u, 0x24141404u, 0x24141c3eu, 0x24142404u,
    0x24143404u, 0x24143434u, 0x241c043eu, 0x241c242cu, 0x24240424u, 0x24242c0cu, 0x24243424u, 0x242c142cu,
    0x242c241cu, 0x242c3e04u, 0x243e042cu, 0x243e0c04u, 0x243e0c14u, 0x243e1c04u, 0x2c040c14u, 0x2c04240cu,
    0x2c043e04u, 0x2c0c0404u, 0x2c0c0434u, 0x2c0c1434u, 0x2c0c2c2cu, 0x2c140c24u, 0x2c141c14u, 0x2c143e14u,
    0x2c1c0414u, 0x2c1c2c1cu, 0x2c240c04u, 0x2c24141cu, 0x2c24143eu, 0x2c243e14u, 0x2c2c0414u, 0x2c2c1c0cu,
    0x2c342c04u, 0x2c3e1424u, 0x2c3e2414u, 0x34041424u, 0x34042424u, 0x34042434u, 0x34043424u, 0x340c140cu,
    0x340c340cu, 0x34140c3eu, 0x34143424u, 0x341c1c04u, 0x341c1c34u, 0x34242424u, 0x342c042cu, 0x342c2c14u,
    0x34341c1cu, 0x343e041cu, 0x343e140cu, 0x3e04041cu, 0x3e04042cu, 0x3e04043eu, 0x3e040c04u, 0x3e041c14u,
    0x3e042c14u, 0x3e0c1434u, 0x3e0c2404u, 0x3e140c14u, 0x3e14242cu, 0x3e142c14u, 0x3e1c0404u, 0x3e1c0c2cu,
    0x3e1c1c1cu, 0x3e1c3404u, 0x3e24140cu, 0x3e24240cu, 0x3e2c0404u, 0x3e2c0414u, 0x3e2c1424u, 0x3e341c04u,
};

static __device__ __constant__ uint32_t c_nc_iq3s_grid[512] = {
    0x01010101u, 0x01010103u, 0x01010105u, 0x0101010bu, 0x0101010fu, 0x01010301u, 0x01010303u, 0x01010305u,
    0x01010309u, 0x0101030du, 0x01010501u, 0x01010503u, 0x0101050bu, 0x01010707u, 0x01010901u, 0x01010905u,
    0x0101090bu, 0x0101090fu, 0x01010b03u, 0x01010b07u, 0x01010d01u, 0x01010d05u, 0x01010f03u, 0x01010f09u,
    0x01010f0fu, 0x01030101u, 0x01030103u, 0x01030105u, 0x01030109u, 0x01030301u, 0x01030303u, 0x0103030bu,
    0x01030501u, 0x01030507u, 0x0103050fu, 0x01030703u, 0x0103070bu, 0x01030909u, 0x01030d03u, 0x01030d0bu,
    0x01030f05u, 0x01050101u, 0x01050103u, 0x0105010bu, 0x0105010fu, 0x01050301u, 0x01050307u, 0x0105030du,
    0x01050503u, 0x0105050bu, 0x01050701u, 0x01050709u, 0x01050905u, 0x0105090bu, 0x0105090fu, 0x01050b03u,
    0x01050b07u, 0x01050f01u, 0x01050f07u, 0x01070107u, 0x01070303u, 0x0107030bu, 0x01070501u, 0x01070505u,
    0x01070703u, 0x01070707u, 0x0107070du, 0x01070909u, 0x01070b01u, 0x01070b05u, 0x01070d0fu, 0x01070f03u,
    0x01070f0bu, 0x01090101u, 0x01090307u, 0x0109030fu, 0x01090503u, 0x01090509u, 0x01090705u, 0x01090901u,
    0x01090907u, 0x01090b03u, 0x01090f01u, 0x010b0105u, 0x010b0109u, 0x010b0501u, 0x010b0505u, 0x010b050du,
    0x010b0707u, 0x010b0903u, 0x010b090bu, 0x010b090fu, 0x010b0d0du, 0x010b0f07u, 0x010d010du, 0x010d0303u,
    0x010d0307u, 0x010d0703u, 0x010d0b05u, 0x010d0f03u, 0x010f0101u, 0x010f0105u, 0x010f0109u, 0x010f0501u,
    0x010f0505u, 0x010f050du, 0x010f0707u, 0x010f0b01u, 0x010f0b09u, 0x03010101u, 0x03010103u, 0x03010105u,
    0x03010109u, 0x03010301u, 0x03010303u, 0x03010307u, 0x0301030bu, 0x0301030fu, 0x03010501u, 0x03010505u,
    0x03010703u, 0x03010709u, 0x0301070du, 0x03010b09u, 0x03010b0du, 0x03010d03u, 0x03010f05u, 0x03030101u,
    0x03030103u, 0x03030107u, 0x0303010du, 0x03030301u, 0x03030309u, 0x03030503u, 0x03030701u, 0x03030707u,
    0x03030903u, 0x03030b01u, 0x03030b05u, 0x03030f01u, 0x03030f0du, 0x03050101u, 0x03050305u, 0x0305030bu,
    0x0305030fu, 0x03050501u, 0x03050509u, 0x03050705u, 0x03050901u, 0x03050907u, 0x03050b0bu, 0x03050d01u,
    0x03050f05u, 0x03070103u, 0x03070109u, 0x0307010fu, 0x03070301u, 0x03070307u, 0x03070503u, 0x0307050fu,
    0x03070701u, 0x03070709u, 0x03070903u, 0x03070d05u, 0x03070f01u, 0x03090107u, 0x0309010bu, 0x03090305u,
    0x03090309u, 0x03090703u, 0x03090707u, 0x03090905u, 0x0309090du, 0x03090b01u, 0x03090b09u, 0x030b0103u,
    0x030b0301u, 0x030b0307u, 0x030b0503u, 0x030b0701u, 0x030b0705u, 0x030b0b03u, 0x030d0501u, 0x030d0509u,
    0x030d050fu, 0x030d0909u, 0x030d090du, 0x030f0103u, 0x030f0107u, 0x030f0301u, 0x030f0305u, 0x030f0503u,
    0x030f070bu, 0x030f0903u, 0x030f0d05u, 0x030f0f01u, 0x05010101u, 0x05010103u, 0x05010107u, 0x0501010bu,
    0x0501010fu, 0x05010301u, 0x05010305u, 0x05010309u, 0x0501030du, 0x05010503u, 0x05010507u, 0x0501050fu,
    0x05010701u, 0x05010705u, 0x05010903u, 0x05010907u, 0x0501090bu, 0x05010b01u, 0x05010b05u, 0x05010d0fu,
    0x05010f01u, 0x05010f07u, 0x05010f0bu, 0x05030101u, 0x05030105u, 0x05030301u, 0x05030307u, 0x0503030fu,
    0x05030505u, 0x0503050bu, 0x05030703u, 0x05030709u, 0x05030905u, 0x05030b03u, 0x05050103u, 0x05050109u,
    0x0505010fu, 0x05050503u, 0x05050507u, 0x05050701u, 0x0505070fu, 0x05050903u, 0x05050b07u, 0x05050b0fu,
    0x05050f03u, 0x05050f09u, 0x05070101u, 0x05070105u, 0x0507010bu, 0x05070303u, 0x05070505u, 0x05070509u,
    0x05070703u, 0x05070707u, 0x05070905u, 0x05070b01u, 0x05070d0du, 0x05090103u, 0x0509010fu, 0x05090501u,
    0x05090507u, 0x05090705u, 0x0509070bu, 0x05090903u, 0x05090f05u, 0x05090f0bu, 0x050b0109u, 0x050b0303u,
    0x050b0505u, 0x050b070fu, 0x050b0901u, 0x050b0b07u, 0x050b0f01u, 0x050d0101u, 0x050d0105u, 0x050d010fu,
    0x050d0503u, 0x050d0b0bu, 0x050d0d03u, 0x050f010bu, 0x050f0303u, 0x050f050du, 0x050f0701u, 0x050f0907u,
    0x050f0b01u, 0x07010105u, 0x07010303u, 0x07010307u, 0x0701030bu, 0x0701030fu, 0x07010505u, 0x07010703u,
    0x07010707u, 0x0701070bu, 0x07010905u, 0x07010909u, 0x0701090fu, 0x07010b03u, 0x07010d07u, 0x07010f03u,
    0x07030103u, 0x07030107u, 0x0703010bu, 0x07030309u, 0x07030503u, 0x07030507u, 0x07030901u, 0x07030d01u,
    0x07030f05u, 0x07030f0du, 0x07050101u, 0x07050305u, 0x07050501u, 0x07050705u, 0x07050709u, 0x07050b01u,
    0x07070103u, 0x07070301u, 0x07070309u, 0x07070503u, 0x07070507u, 0x0707050fu, 0x07070701u, 0x07070903u,
    0x07070907u, 0x0707090fu, 0x07070b0bu, 0x07070f07u, 0x07090107u, 0x07090303u, 0x0709030du, 0x07090505u,
    0x07090703u, 0x07090b05u, 0x07090d01u, 0x07090d09u, 0x070b0103u, 0x070b0301u, 0x070b0305u, 0x070b050bu,
    0x070b0705u, 0x070b0909u, 0x070b0b0du, 0x070b0f07u, 0x070d030du, 0x070d0903u, 0x070f0103u, 0x070f0107u,
    0x070f0501u, 0x070f0505u, 0x070f070bu, 0x09010101u, 0x09010109u, 0x09010305u, 0x09010501u, 0x09010509u,
    0x0901050fu, 0x09010705u, 0x09010903u, 0x09010b01u, 0x09010f01u, 0x09030105u, 0x0903010fu, 0x09030303u,
    0x09030307u, 0x09030505u, 0x09030701u, 0x0903070bu, 0x09030907u, 0x09030b03u, 0x09030b0bu, 0x09050103u,
    0x09050107u, 0x09050301u, 0x0905030bu, 0x09050503u, 0x09050707u, 0x09050901u, 0x09050b0fu, 0x09050d05u,
    0x09050f01u, 0x09070109u, 0x09070303u, 0x09070307u, 0x09070501u, 0x09070505u, 0x09070703u, 0x0907070bu,
    0x09090101u, 0x09090105u, 0x09090509u, 0x0909070fu, 0x09090901u, 0x09090f03u, 0x090b010bu, 0x090b010fu,
    0x090b0503u, 0x090b0d05u, 0x090d0307u, 0x090d0709u, 0x090d0d01u, 0x090f0301u, 0x090f030bu, 0x090f0701u,
    0x090f0907u, 0x090f0b03u, 0x0b010105u, 0x0b010301u, 0x0b010309u, 0x0b010505u, 0x0b010901u, 0x0b010909u,
    0x0b01090fu, 0x0b010b05u, 0x0b010d0du, 0x0b010f09u, 0x0b030103u, 0x0b030107u, 0x0b03010bu, 0x0b030305u,
    0x0b030503u, 0x0b030705u, 0x0b030f05u, 0x0b050101u, 0x0b050303u, 0x0b050507u, 0x0b050701u, 0x0b05070du,
    0x0b050b07u, 0x0b070105u, 0x0b07010fu, 0x0b070301u, 0x0b07050fu, 0x0b070909u, 0x0b070b03u, 0x0b070d0bu,
    0x0b070f07u, 0x0b090103u, 0x0b090109u, 0x0b090501u, 0x0b090705u, 0x0b09090du, 0x0b0b0305u, 0x0b0b050du,
    0x0b0b0b03u, 0x0b0b0b07u, 0x0b0d0905u, 0x0b0f0105u, 0x0b0f0109u, 0x0b0f0505u, 0x0d010303u, 0x0d010307u,
    0x0d01030bu, 0x0d010703u, 0x0d010707u, 0x0d010d01u, 0x0d030101u, 0x0d030501u, 0x0d03050fu, 0x0d030d09u,
    0x0d050305u, 0x0d050709u, 0x0d050905u, 0x0d050b0bu, 0x0d050d05u, 0x0d050f01u, 0x0d070101u, 0x0d070309u,
    0x0d070503u, 0x0d070901u, 0x0d09050bu, 0x0d090907u, 0x0d090d05u, 0x0d0b0101u, 0x0d0b0107u, 0x0d0b0709u,
    0x0d0b0d01u, 0x0d0d010bu, 0x0d0d0901u, 0x0d0f0303u, 0x0d0f0307u, 0x0f010101u, 0x0f010109u, 0x0f01010fu,
    0x0f010501u, 0x0f010505u, 0x0f01070du, 0x0f010901u, 0x0f010b09u, 0x0f010d05u, 0x0f030105u, 0x0f030303u,
    0x0f030509u, 0x0f030907u, 0x0f03090bu, 0x0f050103u, 0x0f050109u, 0x0f050301u, 0x0f05030du, 0x0f050503u,
    0x0f050701u, 0x0f050b03u, 0x0f070105u, 0x0f070705u, 0x0f07070bu, 0x0f070b07u, 0x0f090103u, 0x0f09010bu,
    0x0f090307u, 0x0f090501u, 0x0f090b01u, 0x0f0b0505u, 0x0f0b0905u, 0x0f0d0105u, 0x0f0d0703u, 0x0f0f0101u,
};

typedef struct {
    float   d;
    int32_t sum_q;
    int8_t  qs[32];
} nc_q8_block_dev;

typedef struct {
    int32_t tok_idx;
    int32_t pick_k;
    int32_t slot;
    int32_t pad;
} nc_hot_task_dev;

__device__ __forceinline__ float nc_bf16_to_f32(uint16_t h) {
    return __uint_as_float(((uint32_t)h) << 16);
}

__device__ __forceinline__ float nc_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    if (exp == 0) {
        if (mant == 0) return __uint_as_float(sign);
        while ((mant & 0x0400u) == 0) {
            mant <<= 1;
            exp--;
        }
        exp++;
        mant &= ~0x0400u;
        uint32_t fexp = (exp + (127u - 15u)) << 23;
        return __uint_as_float(sign | fexp | (mant << 13));
    }
    if (exp == 31u) {
        if (mant) return __uint_as_float(sign | 0x7FC00000u | (mant << 13));
        return __uint_as_float(sign | 0x7F800000u);
    }
    uint32_t fexp = (exp + (127u - 15u)) << 23;
    return __uint_as_float(sign | fexp | (mant << 13));
}

// 0.5f * 2^(e - 127) = 2^(e - 128), exact across normal and subnormal ranges.
__device__ __forceinline__ float nc_e8m0_half_to_f32(uint8_t e) {
    if (e == 0u)   return __uint_as_float(0x00200000u); // 2^-128
    if (e == 1u)   return __uint_as_float(0x00400000u); // 2^-127
    if (e == 255u) return __uint_as_float(0x7F800000u); // matches quants.c g_e8m0_half[255]
    return __uint_as_float(((uint32_t)(e - 1u)) << 23);
}

// Bit-identical device twin of src/pmath.h pm_ldexp2 + pm_exp_d + p_expf + p_tanhf.
__device__ __forceinline__ double nc_pm_ldexp2_d(double x, int k) {
    while (k > 1000) {
        x = __dmul_rn(x, __longlong_as_double((long long)(1000 + 1023) << 52));
        k -= 1000;
    }
    while (k < -1000) {
        x = __dmul_rn(x, __longlong_as_double((long long)(-1000 + 1023) << 52));
        k += 1000;
    }
    double s = __longlong_as_double((long long)(k + 1023) << 52);
    return __dmul_rn(x, s);
}

__device__ __forceinline__ double nc_pm_exp_d(double x) {
    if (x != x) return x;
    if (x > 709.0) return __longlong_as_double(0x7FF0000000000000LL);
    if (x < -745.0) return 0.0;
    const double ln2_hi  = 6.93147180369123816490e-01;
    const double ln2_lo  = 1.90821492927058770002e-10;
    const double inv_ln2 = 1.44269504088896338700e+00;
    double kd = __dmul_rn(x, inv_ln2);
    int k = (int)(kd >= 0.0 ? __dadd_rn(kd, 0.5) : __dsub_rn(kd, 0.5));
    double dk = (double)k;
    double r = __dsub_rn(__dsub_rn(x, __dmul_rn(dk, ln2_hi)), __dmul_rn(dk, ln2_lo));
    double p = 1.0 / 6227020800.0;
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 479001600.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 39916800.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 3628800.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 362880.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 40320.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 5040.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 720.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 120.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 24.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 6.0);
    p = __dadd_rn(__dmul_rn(p, r), 0.5);
    p = __dadd_rn(__dmul_rn(p, r), 1.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0);
    return nc_pm_ldexp2_d(p, k);
}

__device__ __forceinline__ float nc_p_expf(float x) {
    const double ln2_hi  = 6.93147180369123816490e-01;
    const double ln2_lo  = 1.90821492927058770002e-10;
    const double inv_ln2 = 1.44269504088896338700e+00;
    double xd = (double)x;
    double xc = xd < 89.0 ? xd : 89.0;
    xc = xc > -104.0 ? xc : -104.0;
    double kd = __dmul_rn(xc, inv_ln2);
    int k = (int)__dadd_rn(kd, kd >= 0.0 ? 0.5 : -0.5);
    double dk = (double)k;
    double r = __dsub_rn(__dsub_rn(xc, __dmul_rn(dk, ln2_hi)), __dmul_rn(dk, ln2_lo));
    double p = 1.0 / 6227020800.0;
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 479001600.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 39916800.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 3628800.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 362880.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 40320.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 5040.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 720.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 120.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 24.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0 / 6.0);
    p = __dadd_rn(__dmul_rn(p, r), 0.5);
    p = __dadd_rn(__dmul_rn(p, r), 1.0);
    p = __dadd_rn(__dmul_rn(p, r), 1.0);
    double s = __longlong_as_double((long long)(k + 1023) << 52);
    float ef = __double2float_rn(__dmul_rn(p, s));
    uint32_t xb = __float_as_uint(x);
    uint32_t qb = xb | 0x00400000u;
    uint32_t eb = __float_as_uint(ef);
    uint32_t is_nan = 0u - (uint32_t)((xb & 0x7fffffffu) > 0x7f800000u);
    return __uint_as_float((qb & is_nan) | (eb & ~is_nan));
}

__device__ __forceinline__ float nc_p_tanhf(float x) {
    double xd = (double)x;
    if (xd > 20.0) return 1.0f;
    if (xd < -20.0) return -1.0f;
    if (xd < 1e-4 && xd > -1e-4) {
        double x2 = __dmul_rn(xd, xd);
        double t = __dsub_rn(1.0, __dmul_rn(x2, 1.0 / 3.0));
        return __double2float_rn(__dmul_rn(xd, t));
    }
    double e = nc_pm_exp_d(__dmul_rn(2.0, xd));
    return __double2float_rn(__ddiv_rn(__dsub_rn(e, 1.0), __dadd_rn(e, 1.0)));
}

__device__ __forceinline__ float nc_silu_f32(float x) {
    return __fdiv_rn(x, __fadd_rn(1.0f, nc_p_expf(-x)));
}

__device__ __forceinline__ float nc_sigmoid_f32(float x) {
    return __fdiv_rn(1.0f, __fadd_rn(1.0f, nc_p_expf(-x)));
}

__device__ __forceinline__ float nc_softplus_f32(float x) {
    if (x > 20.0f) return x;
    double e = nc_pm_exp_d((double)x);
    // log1p(e) via double log
    double y = __dadd_rn(1.0, e);
    long long bits = __double_as_longlong(y);
    int k = (int)((bits >> 52) & 0x7FF) - 1023;
    double m = __longlong_as_double((bits & 0x000FFFFFFFFFFFFFLL) | 0x3FF0000000000000LL);
    if (m > 1.4142135623730951) {
        m = __dmul_rn(m, 0.5);
        k++;
    }
    double f = __ddiv_rn(__dsub_rn(m, 1.0), __dadd_rn(m, 1.0));
    double f2 = __dmul_rn(f, f);
    double p = 2.0 / 15.0;
    p = __dadd_rn(__dmul_rn(p, f2), 2.0 / 13.0);
    p = __dadd_rn(__dmul_rn(p, f2), 2.0 / 11.0);
    p = __dadd_rn(__dmul_rn(p, f2), 2.0 / 9.0);
    p = __dadd_rn(__dmul_rn(p, f2), 2.0 / 7.0);
    p = __dadd_rn(__dmul_rn(p, f2), 2.0 / 5.0);
    p = __dadd_rn(__dmul_rn(p, f2), 2.0 / 3.0);
    p = __dadd_rn(__dmul_rn(p, f2), 2.0);
    double ln_m = __dmul_rn(f, p);
    const double ln2 = 6.93147180559945309417e-01;
    return __double2float_rn(__dadd_rn(__dmul_rn((double)k, ln2), ln_m));
}

__device__ __forceinline__ float nc_clamped_relu2_val(float x) {
    if (!(x > 0.0f)) return 0.0f;
    float t = nc_p_tanhf(__fmul_rn(x, 0.0625f));
    float c = __fmul_rn(16.0f, t);
    return c > 0.0f ? __fmul_rn(c, c) : 0.0f;
}

// Round-to-nearest ties-away-from-zero matching C99 roundf on finite floats.
__device__ __forceinline__ int8_t nc_round_i8_clamped(float v) {
    float a = fabsf(v);
    int iv = (int)__fadd_rn(a, 0.5f);
    // Exact half-way check: if a + 0.5 rounded to even in float (only for large
    // floats >= 2^23, impossible here since a <= 127.5), iv is exact floor(a + 0.5).
    if (__fsub_rn((float)iv, a) > 0.5f) iv--;
    if (iv > 127) iv = 127;
    return (int8_t)(v < 0.0f ? -iv : iv);
}

__device__ __forceinline__ void nc_quantize_one_q8_block(const float *xp, nc_q8_block_dev *dst) {
    float amax = 0.0f;
    for (int j = 0; j < 32; j++) {
        float av = fabsf(xp[j]);
        if (av > amax) amax = av;
    }
    float d = __fdiv_rn(amax, 127.0f);
    float id = d != 0.0f ? __fdiv_rn(1.0f, d) : 0.0f;
    int32_t sq = 0;
    for (int j = 0; j < 32; j++) {
        int8_t q = nc_round_i8_clamped(__fmul_rn(xp[j], id));
        dst->qs[j] = q;
        sq += (int32_t)q;
    }
    dst->d = d;
    dst->sum_q = sq;
}

__device__ __forceinline__ uint16_t nc_u16_le(const unsigned char *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

__device__ __forceinline__ uint32_t nc_u32_le(const unsigned char *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

__device__ __forceinline__ void nc_get_scale_min_k4(int j, const unsigned char *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (uint8_t)((q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)   | ((q[j - 0] >> 6) << 4));
    }
}

__device__ __forceinline__ float nc_q4k_elem_f32(const unsigned char *blk, int ib, int l) {
    float dall = nc_f16_to_f32(nc_u16_le(blk + 0));
    float dmin = nc_f16_to_f32(nc_u16_le(blk + 2));
    uint8_t sc, mn;
    nc_get_scale_min_k4(ib, blk + 4, &sc, &mn);
    float d = __fmul_rn(dall, (float)sc);
    float m = __fmul_rn(dmin, (float)mn);
    uint8_t qb = blk[16 + (ib >> 1) * 32 + l];
    uint8_t qv = (ib & 1) ? (qb >> 4) : (qb & 0xFu);
    return __fsub_rn(__fmul_rn(d, (float)qv), m);
}

__device__ __forceinline__ float nc_q5k_elem_f32(const unsigned char *blk, int ib, int l) {
    float dall = nc_f16_to_f32(nc_u16_le(blk + 0));
    float dmin = nc_f16_to_f32(nc_u16_le(blk + 2));
    uint8_t sc, mn;
    nc_get_scale_min_k4(ib, blk + 4, &sc, &mn);
    float d = __fmul_rn(dall, (float)sc);
    float m = __fmul_rn(dmin, (float)mn);
    uint8_t qb = blk[48 + (ib >> 1) * 32 + l];
    uint8_t qlo = (ib & 1) ? (qb >> 4) : (qb & 0xFu);
    uint8_t qhi = (blk[16 + l] & (uint8_t)(1u << ib)) ? 16u : 0u;
    return __fsub_rn(__fmul_rn(d, (float)(qlo + qhi)), m);
}

__device__ __forceinline__ float nc_q6k_elem_f32(const unsigned char *blk, int ib, int l) {
    float dall = nc_f16_to_f32(nc_u16_le(blk + 208));
    int half_i = ib >> 2;
    int sub4   = ib & 3;
    uint8_t qlb = blk[half_i * 64 + ((sub4 & 1) ? 32 : 0) + l];
    uint8_t qhb = blk[128 + half_i * 32 + l];
    uint8_t qlo = (sub4 >= 2) ? (qlb >> 4) : (qlb & 0xFu);
    uint8_t qhi = (qhb >> (2 * sub4)) & 3u;
    int qv = (int)(qlo | (qhi << 4)) - 32;
    int sc = (int)(int8_t)blk[192 + ib * 2 + (l >> 4)];
    return __fmul_rn(__fmul_rn(dall, (float)sc), (float)qv);
}

__device__ __forceinline__ float nc_emb_elem_val(const unsigned char *emb, int emb_type, int32_t tok, int D, int d) {
    if (emb_type == 8) { // T_Q8_0 (34 bytes per 32 elements)
        size_t row_bytes = (size_t)(D >> 5) * 34u;
        const unsigned char *blk = emb + (size_t)tok * row_bytes + (size_t)(d >> 5) * 34u;
        uint16_t dh = nc_u16_le(blk);
        int8_t q = (int8_t)blk[2 + (d & 31)];
        return __fmul_rn(nc_f16_to_f32(dh), (float)q);
    }
    if (emb_type == 12) { // T_Q4_K (144 bytes per 256 elements)
        size_t row_bytes = (size_t)(D >> 8) * 144u;
        const unsigned char *blk = emb + (size_t)tok * row_bytes + (size_t)(d >> 8) * 144u;
        return nc_q4k_elem_f32(blk, (d >> 5) & 7, d & 31);
    }
    if (emb_type == 13) { // T_Q5_K (176 bytes per 256 elements)
        size_t row_bytes = (size_t)(D >> 8) * 176u;
        const unsigned char *blk = emb + (size_t)tok * row_bytes + (size_t)(d >> 8) * 176u;
        return nc_q5k_elem_f32(blk, (d >> 5) & 7, d & 31);
    }
    if (emb_type == 14) { // T_Q6_K (210 bytes per 256 elements)
        size_t row_bytes = (size_t)(D >> 8) * 210u;
        const unsigned char *blk = emb + (size_t)tok * row_bytes + (size_t)(d >> 8) * 210u;
        return nc_q6k_elem_f32(blk, (d >> 5) & 7, d & 31);
    }
    if (emb_type == 30) { // T_BF16
        const uint16_t *row = (const uint16_t *)(emb + (size_t)tok * (size_t)D * 2u);
        return nc_bf16_to_f32(row[d]);
    }
    const float *row = (const float *)(emb + (size_t)tok * (size_t)D * 4u);
    return row[d];
}

// -----------------------------------------------------------------------------
// 1. Token embedding lookup -> 3-stream Wide-Residual initialization
// -----------------------------------------------------------------------------
extern "C" __global__ void nc_embed_init_streams(
    const int32_t *tokens,
    const unsigned char *emb,
    int emb_type,
    float *H_out,
    int D,
    int T)
{
    int t = (int)blockIdx.y;
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= T || d >= D) return;
    int32_t tok = tokens[t];
    float val = nc_emb_elem_val(emb, emb_type, tok, D, d);
    size_t base = (size_t)t * 3u * (size_t)D + (size_t)d;
    H_out[base]                  = val;
    H_out[base + (size_t)D]      = val;
    H_out[base + 2u * (size_t)D] = val;
}

// -----------------------------------------------------------------------------
// 2. Wide-Residual 3-stream read + RMSNorm, plain RMSNorm, and 3-stream write
// -----------------------------------------------------------------------------
extern "C" __global__ void nc_hc_read_rmsnorm(
    const float *H,
    const uint16_t *hc_read_bf16,
    const uint16_t *norm_bf16,
    float *x_out,
    float eps,
    int D,
    int T)
{
    __shared__ double sm_part[256];
    __shared__ float  sm_inv;
    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (t >= T) return;

    float r0 = nc_bf16_to_f32(hc_read_bf16[0]);
    float r1 = nc_bf16_to_f32(hc_read_bf16[1]);
    float r2 = nc_bf16_to_f32(hc_read_bf16[2]);
    const float *H0 = H + (size_t)t * 3u * (size_t)D;
    const float *H1 = H0 + D;
    const float *H2 = H1 + D;

    double ss = 0.0;
    for (int d = tid; d < D; d += 256) {
        float u = __fadd_rn(__fadd_rn(__fmul_rn(r0, H0[d]), __fmul_rn(r1, H1[d])),
                            __fmul_rn(r2, H2[d]));
        double ud = (double)u;
        ss = __dadd_rn(ss, __dmul_rn(ud, ud));
    }
    sm_part[tid] = ss;
    __syncthreads();

    if (tid == 0) {
        double tot = 0.0;
        for (int i = 0; i < 256; i++) tot = __dadd_rn(tot, sm_part[i]);
        float mean_sq = __double2float_rn(__ddiv_rn(tot, (double)D));
        sm_inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean_sq, eps)));
    }
    __syncthreads();

    float inv = sm_inv;
    float *xo = x_out + (size_t)t * (size_t)D;
    for (int d = tid; d < D; d += 256) {
        float u = __fadd_rn(__fadd_rn(__fmul_rn(r0, H0[d]), __fmul_rn(r1, H1[d])),
                            __fmul_rn(r2, H2[d]));
        xo[d] = __fmul_rn(__fmul_rn(u, inv), nc_bf16_to_f32(norm_bf16[d]));
    }
}

extern "C" __global__ void nc_rmsnorm_rows(
    const float *x_in,
    const uint16_t *norm_bf16,
    float *x_out,
    float eps,
    int C,
    int T)
{
    __shared__ double sm_part[256];
    __shared__ float  sm_inv;
    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (t >= T) return;

    const float *xi = x_in + (size_t)t * (size_t)C;
    double ss = 0.0;
    for (int c = tid; c < C; c += 256) {
        double vd = (double)xi[c];
        ss = __dadd_rn(ss, __dmul_rn(vd, vd));
    }
    sm_part[tid] = ss;
    __syncthreads();

    if (tid == 0) {
        double tot = 0.0;
        for (int i = 0; i < 256; i++) tot = __dadd_rn(tot, sm_part[i]);
        float mean_sq = __double2float_rn(__ddiv_rn(tot, (double)C));
        sm_inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean_sq, eps)));
    }
    __syncthreads();

    float inv = sm_inv;
    float *xo = x_out + (size_t)t * (size_t)C;
    for (int c = tid; c < C; c += 256) {
        xo[c] = __fmul_rn(__fmul_rn(xi[c], inv), nc_bf16_to_f32(norm_bf16[c]));
    }
}

extern "C" __global__ void nc_hc_write(
    float *H,
    const float *delta,
    const float *hc_mix_f32,
    const uint16_t *hc_write_bf16,
    int D,
    int T)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = T * D;
    if (idx >= total) return;
    int t = idx / D;
    int d = idx - t * D;

    float *H0 = H + (size_t)t * 3u * (size_t)D + (size_t)d;
    float *H1 = H0 + D;
    float *H2 = H1 + D;
    float h0 = *H0, h1 = *H1, h2 = *H2;
    float del = delta[idx];

    float w0 = nc_bf16_to_f32(hc_write_bf16[0]);
    float w1 = nc_bf16_to_f32(hc_write_bf16[1]);
    float w2 = nc_bf16_to_f32(hc_write_bf16[2]);

    float m0 = __fadd_rn(__fadd_rn(__fmul_rn(hc_mix_f32[0], h0), __fmul_rn(hc_mix_f32[1], h1)),
                         __fmul_rn(hc_mix_f32[2], h2));
    float m1 = __fadd_rn(__fadd_rn(__fmul_rn(hc_mix_f32[3], h0), __fmul_rn(hc_mix_f32[4], h1)),
                         __fmul_rn(hc_mix_f32[5], h2));
    float m2 = __fadd_rn(__fadd_rn(__fmul_rn(hc_mix_f32[6], h0), __fmul_rn(hc_mix_f32[7], h1)),
                         __fmul_rn(hc_mix_f32[8], h2));

    *H0 = __fadd_rn(m0, __fmul_rn(w0, del));
    *H1 = __fadd_rn(m1, __fmul_rn(w1, del));
    *H2 = __fadd_rn(m2, __fmul_rn(w2, del));
}

extern "C" __global__ void nc_add_inplace(float *dst, const float *src, int n) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) dst[i] = __fadd_rn(dst[i], src[i]);
}

extern "C" __global__ void nc_clamped_relu2(const float *x_in, float *y_out, int n) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) y_out[i] = nc_clamped_relu2_val(x_in[i]);
}

// -----------------------------------------------------------------------------
// 3. Width-invariant 8-lane IEEE-754 Q8_0 and BF16 matrix-vector / tile kernels
//    blockDim.x = 256 -> 32 rows per CTA (8 lanes per row), up to 8 cols/tile.
// -----------------------------------------------------------------------------
extern "C" __global__ void nc_matvec_q8_0(
    const unsigned char *W,
    const float *X,
    float *Y,
    int n_in,
    int n_out,
    int T)
{
    int lane8 = (int)(threadIdx.x & 7u);
    int row_in_cta = (int)(threadIdx.x >> 3);
    int row = (int)blockIdx.x * 32 + row_in_cta;
    int t0 = (int)blockIdx.y * 8;
    if (row >= n_out || t0 >= T) return;

    int nc = T - t0;
    if (nc > 8) nc = 8;
    int n_blocks = n_in >> 5;
    size_t row_bytes = (size_t)n_blocks * 34u;
    const unsigned char *wrow = W + (size_t)row * row_bytes;

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (int b = lane8; b < n_blocks; b += 8) {
        const unsigned char *blk = wrow + (size_t)b * 34u;
        const uint16_t *u16 = (const uint16_t *)blk;
        float wd = nc_f16_to_f32(u16[0]);
        float qf[32];
        #pragma unroll
        for (int p = 0; p < 16; p++) {
            uint16_t pair = u16[1 + p];
            qf[2 * p + 0] = (float)(int8_t)(pair & 0xFFu);
            qf[2 * p + 1] = (float)(int8_t)(pair >> 8);
        }
        int x_off = b * 32;
        const float *x_base = X + (size_t)t0 * (size_t)n_in + x_off;
        for (int c = 0; c < nc; c++) {
            const float *xc = x_base + (size_t)c * (size_t)n_in;
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 32; j++) s = __fadd_rn(s, __fmul_rn(qf[j], xc[j]));
            acc[c] = __fadd_rn(acc[c], __fmul_rn(wd, s));
        }
    }

    for (int c = 0; c < nc; c++) {
        float a = acc[c];
        a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 4, 8));
        a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 2, 8));
        a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 1, 8));
        if (lane8 == 0) Y[(size_t)(t0 + c) * (size_t)n_out + (size_t)row] = a;
    }
}

extern "C" __global__ void nc_matvec_bf16(
    const uint16_t *W,
    const float *X,
    float *Y,
    int n_in,
    int n_out,
    int T)
{
    int lane8 = (int)(threadIdx.x & 7u);
    int row_in_cta = (int)(threadIdx.x >> 3);
    int row = (int)blockIdx.x * 32 + row_in_cta;
    int t0 = (int)blockIdx.y * 8;
    if (row >= n_out || t0 >= T) return;

    int nc = T - t0;
    if (nc > 8) nc = 8;
    int n_blocks = n_in >> 5;
    const uint16_t *wrow = W + (size_t)row * (size_t)n_in;

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (int b = lane8; b < n_blocks; b += 8) {
        int x_off = b * 32;
        const uint16_t *wb = wrow + x_off;
        float wf[32];
        #pragma unroll
        for (int j = 0; j < 32; j++) wf[j] = nc_bf16_to_f32(wb[j]);

        const float *x_base = X + (size_t)t0 * (size_t)n_in + x_off;
        for (int c = 0; c < nc; c++) {
            const float *xc = x_base + (size_t)c * (size_t)n_in;
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 32; j++) s = __fadd_rn(s, __fmul_rn(wf[j], xc[j]));
            acc[c] = __fadd_rn(acc[c], s);
        }
    }

    for (int c = 0; c < nc; c++) {
        float a = acc[c];
        a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 4, 8));
        a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 2, 8));
        a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 1, 8));
        if (lane8 == 0) Y[(size_t)(t0 + c) * (size_t)n_out + (size_t)row] = a;
    }
}

extern "C" __global__ void nc_matvec_q4_K(
    const unsigned char *W,
    const float *X,
    float *Y,
    int n_in,
    int n_out,
    int T)
{
    int lane8 = (int)(threadIdx.x & 7u);
    int row = (int)blockIdx.x * 32 + (int)(threadIdx.x >> 3);
    int t0 = (int)blockIdx.y * 8;
    if (row >= n_out || t0 >= T) return;

    int nc = (T - t0) < 8 ? (T - t0) : 8;
    int n_blocks = n_in >> 5;
    size_t row_bytes = (size_t)(n_in >> 8) * 144u;
    const unsigned char *wrow = W + (size_t)row * row_bytes;

    float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    for (int b = lane8; b < n_blocks; b += 8) {
        const unsigned char *blk = wrow + (size_t)(b >> 3) * 144u;
        int ib = b & 7;
        float wf[32];
        #pragma unroll
        for (int j = 0; j < 32; j++) wf[j] = nc_q4k_elem_f32(blk, ib, j);
        const float *x_base = X + (size_t)t0 * (size_t)n_in + b * 32;
        for (int c = 0; c < nc; c++) {
            const float *xc = x_base + (size_t)c * (size_t)n_in;
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 32; j++) s = __fadd_rn(s, __fmul_rn(wf[j], xc[j]));
            acc[c] = __fadd_rn(acc[c], s);
        }
    }
    for (int c = 0; c < nc; c++) {
        float a = acc[c];
        a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 4, 8));
        a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 2, 8));
        a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 1, 8));
        if (lane8 == 0) Y[(size_t)(t0 + c) * (size_t)n_out + (size_t)row] = a;
    }
}

extern "C" __global__ void nc_matvec_q5_K(
    const unsigned char *W,
    const float *X,
    float *Y,
    int n_in,
    int n_out,
    int T)
{
    int lane8 = (int)(threadIdx.x & 7u);
    int row = (int)blockIdx.x * 32 + (int)(threadIdx.x >> 3);
    int t0 = (int)blockIdx.y * 8;
    if (row >= n_out || t0 >= T) return;

    int nc = (T - t0) < 8 ? (T - t0) : 8;
    int n_blocks = n_in >> 5;
    size_t row_bytes = (size_t)(n_in >> 8) * 176u;
    const unsigned char *wrow = W + (size_t)row * row_bytes;

    float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    for (int b = lane8; b < n_blocks; b += 8) {
        const unsigned char *blk = wrow + (size_t)(b >> 3) * 176u;
        int ib = b & 7;
        float wf[32];
        #pragma unroll
        for (int j = 0; j < 32; j++) wf[j] = nc_q5k_elem_f32(blk, ib, j);
        const float *x_base = X + (size_t)t0 * (size_t)n_in + b * 32;
        for (int c = 0; c < nc; c++) {
            const float *xc = x_base + (size_t)c * (size_t)n_in;
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 32; j++) s = __fadd_rn(s, __fmul_rn(wf[j], xc[j]));
            acc[c] = __fadd_rn(acc[c], s);
        }
    }
    for (int c = 0; c < nc; c++) {
        float a = acc[c];
        a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 4, 8));
        a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 2, 8));
        a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 1, 8));
        if (lane8 == 0) Y[(size_t)(t0 + c) * (size_t)n_out + (size_t)row] = a;
    }
}

extern "C" __global__ void nc_matvec_q6_K(
    const unsigned char *W,
    const float *X,
    float *Y,
    int n_in,
    int n_out,
    int T)
{
    int lane8 = (int)(threadIdx.x & 7u);
    int row = (int)blockIdx.x * 32 + (int)(threadIdx.x >> 3);
    int t0 = (int)blockIdx.y * 8;
    if (row >= n_out || t0 >= T) return;

    int nc = (T - t0) < 8 ? (T - t0) : 8;
    int n_blocks = n_in >> 5;
    size_t row_bytes = (size_t)(n_in >> 8) * 210u;
    const unsigned char *wrow = W + (size_t)row * row_bytes;

    float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
    for (int b = lane8; b < n_blocks; b += 8) {
        const unsigned char *blk = wrow + (size_t)(b >> 3) * 210u;
        int ib = b & 7;
        float wf[32];
        #pragma unroll
        for (int j = 0; j < 32; j++) wf[j] = nc_q6k_elem_f32(blk, ib, j);
        const float *x_base = X + (size_t)t0 * (size_t)n_in + b * 32;
        for (int c = 0; c < nc; c++) {
            const float *xc = x_base + (size_t)c * (size_t)n_in;
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 32; j++) s = __fadd_rn(s, __fmul_rn(wf[j], xc[j]));
            acc[c] = __fadd_rn(acc[c], s);
        }
    }
    for (int c = 0; c < nc; c++) {
        float a = acc[c];
        a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 4, 8));
        a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 2, 8));
        a = __fadd_rn(a, __shfl_down_sync(0xffffffffu, a, 1, 8));
        if (lane8 == 0) Y[(size_t)(t0 + c) * (size_t)n_out + (size_t)row] = a;
    }
}

// -----------------------------------------------------------------------------
// 4. Depth-3 Gated DeltaProduct (GDP): causal K=4 conv1d + register-fused S_h
// -----------------------------------------------------------------------------
extern "C" __global__ void nc_gdp_conv_silu(
    const float *q_raw,
    const float *k_raw,
    const float *v_raw,
    const uint16_t *conv_w_bf16,
    unsigned char *conv_ring_base,
    uint64_t slot_stride_bytes,
    int slot_in,
    int verify_ring,
    float *conv_out,
    int qdim,
    int kdim,
    int vdim,
    int T,
    int reset_state)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int cdim = qdim + kdim + vdim;
    if (c >= cdim) return;

    const uint16_t *kw = conv_w_bf16 + (size_t)c * 4u;
    float w0 = nc_bf16_to_f32(kw[0]);
    float w1 = nc_bf16_to_f32(kw[1]);
    float w2 = nc_bf16_to_f32(kw[2]);
    float w3 = nc_bf16_to_f32(kw[3]);

    float *conv_in = (float *)(conv_ring_base + (uint64_t)slot_in * slot_stride_bytes);
    float h0 = reset_state ? 0.0f : conv_in[c];
    float h1 = reset_state ? 0.0f : conv_in[cdim + c];
    float h2 = reset_state ? 0.0f : conv_in[2 * cdim + c];

    for (int t = 0; t < T; t++) {
        float zt;
        if (c < qdim) {
            zt = q_raw[(size_t)t * (size_t)qdim + (size_t)c];
        } else if (c < qdim + kdim) {
            zt = k_raw[(size_t)t * (size_t)kdim + (size_t)(c - qdim)];
        } else {
            zt = v_raw[(size_t)t * (size_t)vdim + (size_t)(c - qdim - kdim)];
        }
        float acc = __fadd_rn(__fadd_rn(__fmul_rn(w0, h0), __fmul_rn(w1, h1)),
                              __fadd_rn(__fmul_rn(w2, h2), __fmul_rn(w3, zt)));
        conv_out[(size_t)t * (size_t)cdim + (size_t)c] = nc_silu_f32(acc);
        h0 = h1;
        h1 = h2;
        h2 = zt;
        if (verify_ring) {
            int dst_slot = (slot_in + 1 + t) % 5;
            float *conv_dst = (float *)(conv_ring_base + (uint64_t)dst_slot * slot_stride_bytes);
            conv_dst[c]            = h0;
            conv_dst[cdim + c]     = h1;
            conv_dst[2 * cdim + c] = h2;
        }
    }

    if (!verify_ring) {
        conv_in[c]            = h0;
        conv_in[cdim + c]     = h1;
        conv_in[2 * cdim + c] = h2;
    }
}

extern "C" __global__ void nc_gdp_prep_qkv_gates(
    const float *conv_out,
    const float *alpha_raw,
    const float *beta_raw,
    const float *ssm_a,
    const uint16_t *ssm_dt_bf16,
    float *q_out,
    float *k_out,
    float *v_out,
    float *decay_out,
    float *beta_out,
    int H,
    int K_qk,
    int V_dim,
    int T)
{
    int h = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int l = (int)threadIdx.x; // 0..31 (1 warp)
    if (h >= H || t >= T) return;

    int qdim = H * K_qk;
    int kdim = 3 * qdim;
    int vdim = 3 * H * V_dim;
    int cdim = qdim + kdim + vdim;
    const float *crow = conv_out + (size_t)t * (size_t)cdim;

    // 1. L2-normalize q[t, h] and divide by sqrt(K_qk)
    const float *qsrc = crow + h * K_qk;
    float *qdst = q_out + ((size_t)t * (size_t)H + (size_t)h) * (size_t)K_qk;
    double qss = 0.0;
    for (int p = l; p < K_qk; p += 32) {
        double v = (double)qsrc[p];
        qss = __dadd_rn(qss, __dmul_rn(v, v));
    }
    for (int off = 16; off > 0; off >>= 1)
        qss = __dadd_rn(qss, __shfl_down_sync(0xffffffffu, qss, off));
    float q_sum_sq = __double2float_rn(__shfl_sync(0xffffffffu, qss, 0));
    float q_scale = __fdiv_rn(1.0f, __fmul_rn(__fsqrt_rn(__fadd_rn(q_sum_sq, 1e-6f)),
                                              __fsqrt_rn((float)K_qk)));
    for (int p = l; p < K_qk; p += 32)
        qdst[p] = __fmul_rn(qsrc[p], q_scale);

    // 2. L2-normalize k[t, u=0..2, h]
    for (int u = 0; u < 3; u++) {
        const float *ksrc = crow + qdim + (u * H + h) * K_qk;
        float *kdst = k_out + (((size_t)t * 3u + (size_t)u) * (size_t)H + (size_t)h) * (size_t)K_qk;
        double kss = 0.0;
        for (int p = l; p < K_qk; p += 32) {
            double v = (double)ksrc[p];
            kss = __dadd_rn(kss, __dmul_rn(v, v));
        }
        for (int off = 16; off > 0; off >>= 1)
            kss = __dadd_rn(kss, __shfl_down_sync(0xffffffffu, kss, off));
        float k_sum_sq = __double2float_rn(__shfl_sync(0xffffffffu, kss, 0));
        float k_scale = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(k_sum_sq, 1e-6f)));
        for (int p = l; p < K_qk; p += 32)
            kdst[p] = __fmul_rn(ksrc[p], k_scale);
    }

    // 3. Copy v[t, u=0..2, h]
    for (int u = 0; u < 3; u++) {
        const float *vsrc = crow + qdim + kdim + (u * H + h) * V_dim;
        float *vdst = v_out + (((size_t)t * 3u + (size_t)u) * (size_t)H + (size_t)h) * (size_t)V_dim;
        for (int p = l; p < V_dim; p += 32)
            vdst[p] = vsrc[p];
    }

    // 4. Forget gate decay & 3 Householder step betas
    if (l == 0) {
        float al = alpha_raw[(size_t)t * (size_t)H + (size_t)h];
        float dt = nc_bf16_to_f32(ssm_dt_bf16[h]);
        float g  = __fmul_rn(ssm_a[h], nc_softplus_f32(__fadd_rn(al, dt)));
        decay_out[(size_t)t * (size_t)H + (size_t)h] = nc_p_expf(g);
        for (int u = 0; u < 3; u++) {
            float bl = beta_raw[(size_t)t * 3u * (size_t)H + (size_t)(u * H + h)];
            beta_out[((size_t)t * 3u + (size_t)u) * (size_t)H + (size_t)h] = nc_sigmoid_f32(bl);
        }
    }
}

// Register-fused sm_120 GDP recurrence: holds S_h [V_dim <= 64, K_qk <= 128]
// entirely in warp registers (32 FP32 regs/thread for 64x128) across all 3
// sequential rank-1 Householder/delta updates and across all T steps, fusing
// SiLU output gating + per-head RMSNorm before writing S_h back to GDDR7 once.
extern "C" __global__ void nc_gdp_recur_fused(
    const float *q,
    const float *k,
    const float *v,
    const float *decay,
    const float *beta,
    const float *gate_raw,
    const uint16_t *ssm_norm_bf16,
    unsigned char *S_ring_base,
    uint64_t slot_stride_bytes,
    int slot_in,
    int verify_ring,
    float *gdp_out,
    float rms_eps,
    int H,
    int K_qk,
    int V_dim,
    int T,
    int reset_state)
{
    __shared__ float sm_oz[64];
    __shared__ float sm_inv;

    int h = (int)blockIdx.x;
    int l = (int)threadIdx.x; // 0..31
    int w = (int)threadIdx.y; // 0..7
    if (h >= H) return;

    int ck = K_qk >> 5; // 1..4 columns of 32 per lane
    size_t head_off = (size_t)h * (size_t)V_dim * (size_t)K_qk;
    float *Sh_in = (float *)(S_ring_base + (uint64_t)slot_in * slot_stride_bytes) + head_off;

    float s[8][4];
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        int uv = w * 8 + r;
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            int col = c * 32 + l;
            if (!reset_state && uv < V_dim && c < ck) {
                s[r][c] = Sh_in[uv * K_qk + col];
            } else {
                s[r][c] = 0.0f;
            }
        }
    }

    for (int t = 0; t < T; t++) {
        float dec = decay[(size_t)t * (size_t)H + (size_t)h];
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                s[r][c] = __fmul_rn(s[r][c], dec);
            }
        }

        // Three sequential generalized Householder / delta rank-1 updates in registers
        for (int u = 0; u < 3; u++) {
            const float *ku = k + (((size_t)t * 3u + (size_t)u) * (size_t)H + (size_t)h) * (size_t)K_qk;
            const float *vu = v + (((size_t)t * 3u + (size_t)u) * (size_t)H + (size_t)h) * (size_t)V_dim;
            float bet = beta[((size_t)t * 3u + (size_t)u) * (size_t)H + (size_t)h];

            float kj[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                if (c < ck) kj[c] = ku[c * 32 + l];
            }

            #pragma unroll
            for (int r = 0; r < 8; r++) {
                int uv = w * 8 + r;
                if (uv < V_dim) {
                    float p = __fmul_rn(s[r][0], kj[0]);
                    if (ck > 1) p = __fadd_rn(p, __fmul_rn(s[r][1], kj[1]));
                    if (ck > 2) p = __fadd_rn(p, __fmul_rn(s[r][2], kj[2]));
                    if (ck > 3) p = __fadd_rn(p, __fmul_rn(s[r][3], kj[3]));
                    p = __fadd_rn(p, __shfl_down_sync(0xffffffffu, p, 16));
                    p = __fadd_rn(p, __shfl_down_sync(0xffffffffu, p, 8));
                    p = __fadd_rn(p, __shfl_down_sync(0xffffffffu, p, 4));
                    p = __fadd_rn(p, __shfl_down_sync(0xffffffffu, p, 2));
                    p = __fadd_rn(p, __shfl_down_sync(0xffffffffu, p, 1));
                    p = __shfl_sync(0xffffffffu, p, 0);

                    float err = __fmul_rn(__fsub_rn(vu[uv], p), bet);
                    s[r][0] = __fadd_rn(s[r][0], __fmul_rn(err, kj[0]));
                    if (ck > 1) s[r][1] = __fadd_rn(s[r][1], __fmul_rn(err, kj[1]));
                    if (ck > 2) s[r][2] = __fadd_rn(s[r][2], __fmul_rn(err, kj[2]));
                    if (ck > 3) s[r][3] = __fadd_rn(s[r][3], __fmul_rn(err, kj[3]));
                }
            }
        }

        // State readout o_h = S_h @ q_h, SiLU gate, and per-head RMSNorm
        const float *qh = q + ((size_t)t * (size_t)H + (size_t)h) * (size_t)K_qk;
        const float *gh = gate_raw + ((size_t)t * (size_t)H + (size_t)h) * (size_t)V_dim;
        float qj[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            if (c < ck) qj[c] = qh[c * 32 + l];
        }

        #pragma unroll
        for (int r = 0; r < 8; r++) {
            int uv = w * 8 + r;
            if (uv < V_dim) {
                float op = __fmul_rn(s[r][0], qj[0]);
                if (ck > 1) op = __fadd_rn(op, __fmul_rn(s[r][1], qj[1]));
                if (ck > 2) op = __fadd_rn(op, __fmul_rn(s[r][2], qj[2]));
                if (ck > 3) op = __fadd_rn(op, __fmul_rn(s[r][3], qj[3]));
                op = __fadd_rn(op, __shfl_down_sync(0xffffffffu, op, 16));
                op = __fadd_rn(op, __shfl_down_sync(0xffffffffu, op, 8));
                op = __fadd_rn(op, __shfl_down_sync(0xffffffffu, op, 4));
                op = __fadd_rn(op, __shfl_down_sync(0xffffffffu, op, 2));
                op = __fadd_rn(op, __shfl_down_sync(0xffffffffu, op, 1));
                if (l == 0) {
                    sm_oz[uv] = __fmul_rn(op, nc_silu_f32(gh[uv]));
                }
            }
        }
        __syncthreads();

        if (w == 0 && l == 0) {
            double ss = 0.0;
            for (int uv = 0; uv < V_dim; uv++) {
                double vd = (double)sm_oz[uv];
                ss = __dadd_rn(ss, __dmul_rn(vd, vd));
            }
            float mean_sq = __double2float_rn(__ddiv_rn(ss, (double)V_dim));
            sm_inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean_sq, rms_eps)));
        }
        __syncthreads();

        if (w == 0) {
            float inv = sm_inv;
            float *odst = gdp_out + ((size_t)t * (size_t)H + (size_t)h) * (size_t)V_dim;
            const uint16_t *nw = ssm_norm_bf16 + h * V_dim;
            for (int uv = l; uv < V_dim; uv += 32) {
                odst[uv] = __fmul_rn(__fmul_rn(sm_oz[uv], inv), nc_bf16_to_f32(nw[uv]));
            }
        }
        if (verify_ring) {
            int dst_slot = (slot_in + 1 + t) % 5;
            float *Sh_dst = (float *)(S_ring_base + (uint64_t)dst_slot * slot_stride_bytes) + head_off;
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                int uv = w * 8 + r;
                if (uv < V_dim) {
                    #pragma unroll
                    for (int c = 0; c < 4; c++) {
                        if (c < ck) Sh_dst[uv * K_qk + c * 32 + l] = s[r][c];
                    }
                }
            }
        }
        __syncthreads();
    }

    // Write S_t^{(3)} back to GDDR7 once when not writing per-step verify ring slots
    if (!verify_ring) {
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            int uv = w * 8 + r;
            if (uv < V_dim) {
                #pragma unroll
                for (int c = 0; c < 4; c++) {
                    if (c < ck) Sh_in[uv * K_qk + c * 32 + l] = s[r][c];
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 5. Dense Causal NoPE Multi-Query Attention (8 KV-bearing trunk layers)
// -----------------------------------------------------------------------------
extern "C" __global__ void nc_mqa_store_kv(
    const float *k_in,
    const float *v_in,
    float *k_cache,
    float *v_cache,
    int head_dim,
    int pos,
    int T)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = T * head_dim;
    if (idx >= total) return;
    size_t dst_off = (size_t)pos * (size_t)head_dim + (size_t)idx;
    k_cache[dst_off] = k_in[idx];
    v_cache[dst_off] = v_in[idx];
}

extern "C" __global__ void nc_mqa_dense_causal(
    const float *q_in,
    const float *k_cache,
    const float *v_cache,
    float *attn_out,
    int n_head,
    int head_dim,
    int pos,
    int T)
{
    extern __shared__ float sm_scores[];
    __shared__ float sm_wmax[8];
    __shared__ float sm_gmax;
    __shared__ float sm_inv_sum;

    int h = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int tid = (int)threadIdx.x; // 0..255
    int warp = tid >> 5;
    int lane = tid & 31;
    if (h >= n_head || t >= T) return;

    int seq_len = pos + t + 1;
    float scale = __fdiv_rn(1.0f, __fsqrt_rn((float)head_dim));
    const float *qh = q_in + ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)head_dim;

    // Phase 1: 8 warps compute Q.K^T * scale for tau = 0..seq_len-1
    float local_max = -1e38f;
    for (int tau = warp; tau < seq_len; tau += 8) {
        const float *kt = k_cache + (size_t)tau * (size_t)head_dim;
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            dot = __fadd_rn(dot, __fmul_rn(qh[d], kt[d]));
        }
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 16));
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 8));
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 4));
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 2));
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 1));
        if (lane == 0) {
            float sc = __fmul_rn(dot, scale);
            sm_scores[tau] = sc;
            if (sc > local_max) local_max = sc;
        }
    }
    if (lane == 0) sm_wmax[warp] = local_max;
    __syncthreads();

    if (tid == 0) {
        float gm = sm_wmax[0];
        for (int w = 1; w < 8; w++) if (sm_wmax[w] > gm) gm = sm_wmax[w];
        sm_gmax = gm;
    }
    __syncthreads();

    // Phase 2: exp(score - max) and exact sequential softmax denominator
    float gm = sm_gmax;
    for (int tau = tid; tau < seq_len; tau += 256) {
        sm_scores[tau] = nc_p_expf(__fsub_rn(sm_scores[tau], gm));
    }
    __syncthreads();

    if (tid == 0) {
        double zsum = 0.0;
        for (int tau = 0; tau < seq_len; tau++) zsum = __dadd_rn(zsum, (double)sm_scores[tau]);
        sm_inv_sum = __fdiv_rn(1.0f, __double2float_rn(zsum));
    }
    __syncthreads();

    // Phase 3: Coalesced value accumulation (1 thread per head_dim element)
    float inv_z = sm_inv_sum;
    float *odst = attn_out + ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)head_dim;
    for (int d = tid; d < head_dim; d += 256) {
        float acc = 0.0f;
        for (int tau = 0; tau < seq_len; tau++) {
            acc = __fadd_rn(acc, __fmul_rn(sm_scores[tau], v_cache[(size_t)tau * (size_t)head_dim + (size_t)d]));
        }
        odst[d] = __fmul_rn(acc, inv_z);
    }
}

// -----------------------------------------------------------------------------
// 6. Shortcut-MoE Router + Canonical Block-32 Q8 Activation + Native MXFP4
// -----------------------------------------------------------------------------
extern "C" __global__ void nc_moe_route_and_quant(
    const float *gate_logits,
    const float *exp_probs_b,
    const uint16_t *perm_layer,
    const float *z_in,
    uint16_t *slots_out,
    float *weights_out,
    nc_q8_block_dev *zq_out,
    float routed_scale,
    int E,
    int K_used,
    int moe_latent,
    int T)
{
    __shared__ float sm_score[512];
    __shared__ float sm_sel[512];
    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x; // 0..255
    if (t >= T) return;

    const float *gl = gate_logits + (size_t)t * (size_t)E;
    for (int e = tid; e < E; e += 256) {
        float sc = nc_sigmoid_f32(gl[e]);
        sm_score[e] = sc;
        sm_sel[e] = __fadd_rn(sc, exp_probs_b ? exp_probs_b[e] : 0.0f);
    }
    __syncthreads();

    // Thread 0 performs stable descending top-K selection (exact tie-break by smaller e)
    __shared__ int   sm_win[32];
    __shared__ float sm_rw[32];
    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < K_used; k++) {
            int best_e = -1;
            float best_v = -1e38f;
            for (int e = 0; e < E; e++) {
                float v = sm_sel[e];
                if (v > best_v) {
                    best_v = v;
                    best_e = e;
                }
            }
            sm_win[k] = best_e;
            sm_sel[best_e] = -1e38f; // mark picked
            float uw = sm_score[best_e];
            sm_rw[k] = uw;
            wsum = __fadd_rn(wsum, uw);
        }
        float inv_w = wsum > 0.0f ? __fdiv_rn(routed_scale, wsum) : 0.0f;
        for (int k = 0; k < K_used; k++) {
            slots_out[(size_t)t * (size_t)K_used + (size_t)k] = perm_layer[sm_win[k]];
            weights_out[(size_t)t * (size_t)K_used + (size_t)k] = __fmul_rn(sm_rw[k], inv_w);
        }
    }

    // Parallel canonical block-32 Q8 activation quantization of z_in[t]
    int n_blocks = moe_latent >> 5;
    const float *zt = z_in + (size_t)t * (size_t)moe_latent;
    nc_q8_block_dev *zqt = zq_out + (size_t)t * (size_t)n_blocks;
    for (int b = tid; b < n_blocks; b += 256) {
        nc_quantize_one_q8_block(zt + b * 32, &zqt[b]);
    }
}

extern "C" __global__ void nc_quantize_q8_rows(
    const float *x_in,
    nc_q8_block_dev *xq_out,
    int n_cols,
    int n_rows)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int n_blocks_row = n_cols >> 5;
    int total_blocks = n_rows * n_blocks_row;
    if (idx >= total_blocks) return;
    nc_quantize_one_q8_block(x_in + (size_t)idx * 32u, &xq_out[idx]);
}

// Unsigned-biased E2M1 doubled lookup in pure register immediates:
// c = 0..7  -> {12, 13, 14, 15, 16, 18, 20, 24}
// c = 8..15 -> {12, 11, 10,  9,  8,  6,  4,  0}
__device__ __forceinline__ uint32_t nc_e2m1_u8_reg(uint32_t c) {
    const uint64_t lut_lo = 0x181412100F0E0D0CULL;
    const uint64_t lut_hi = 0x00040608090A0B0CULL;
    uint64_t w = (c & 8u) ? lut_hi : lut_lo;
    return (uint32_t)((w >> ((c & 7u) * 8u)) & 0xFFu);
}

__device__ __forceinline__ int32_t nc_mxfp4_block_dot_i32(
    const unsigned char *qs16,
    const nc_q8_block_dev *xb)
{
    const int32_t *x32 = (const int32_t *)(xb->qs); // 4-byte aligned (offset 8 in 40-byte struct)
    int32_t acc = 0;
    #pragma unroll
    for (int g = 0; g < 4; g++) {
        uint32_t b0 = qs16[4 * g + 0];
        uint32_t b1 = qs16[4 * g + 1];
        uint32_t b2 = qs16[4 * g + 2];
        uint32_t b3 = qs16[4 * g + 3];
        int32_t u_lo = (int32_t)(nc_e2m1_u8_reg(b0 & 0xFu) |
                                (nc_e2m1_u8_reg(b1 & 0xFu) << 8) |
                                (nc_e2m1_u8_reg(b2 & 0xFu) << 16) |
                                (nc_e2m1_u8_reg(b3 & 0xFu) << 24));
        int32_t u_hi = (int32_t)(nc_e2m1_u8_reg(b0 >> 4) |
                                (nc_e2m1_u8_reg(b1 >> 4) << 8) |
                                (nc_e2m1_u8_reg(b2 >> 4) << 16) |
                                (nc_e2m1_u8_reg(b3 >> 4) << 24));
        acc = __dp4a(u_lo, x32[g],     acc);
        acc = __dp4a(u_hi, x32[g + 4], acc);
    }
    return acc - 12 * xb->sum_q;
}

// Hot expert stage 1: W1_hot[slot] * zq[tok] -> clamped_relu2 -> hot_h[task]
// Exact 8-lane IEEE-754 tree reduction matching CPU AVX2 / AVX-512 bit-for-bit.
extern "C" __global__ void nc_mxfp4_hot_w1_act(
    const unsigned char *w1_hot,
    const nc_q8_block_dev *zq,
    const nc_hot_task_dev *tasks,
    float *hot_h_out,
    int moe_latent,
    int n_ff_exp,
    int n_tasks)
{
    int lane8 = (int)(threadIdx.x & 7u);
    int row = (int)blockIdx.x * 32 + (int)(threadIdx.x >> 3);
    int task_id = (int)blockIdx.y;
    if (row >= n_ff_exp || task_id >= n_tasks) return;

    nc_hot_task_dev tk = tasks[task_id];
    int n_blocks = moe_latent >> 5;
    size_t row_bytes = (size_t)n_blocks * 17u;
    size_t slice_bytes = (size_t)n_ff_exp * row_bytes;
    const unsigned char *wrow = w1_hot + (size_t)tk.slot * slice_bytes + (size_t)row * row_bytes;
    const nc_q8_block_dev *xb_row = zq + (size_t)tk.tok_idx * (size_t)n_blocks;

    float acc = 0.0f;
    for (int b = lane8; b < n_blocks; b += 8) {
        const unsigned char *wb = wrow + (size_t)b * 17u;
        int32_t ib = nc_mxfp4_block_dot_i32(wb + 1, &xb_row[b]);
        float sc = __fmul_rn(nc_e8m0_half_to_f32(wb[0]), xb_row[b].d);
        acc = __fadd_rn(acc, __fmul_rn((float)ib, sc));
    }

    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 4, 8));
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 2, 8));
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 1, 8));
    if (lane8 == 0) {
        hot_h_out[(size_t)task_id * (size_t)n_ff_exp + (size_t)row] = nc_clamped_relu2_val(acc);
    }
}

// Hot expert stage 2: W2_hot[slot] * hot_hq[task] -> exp_out[tok, pick_k]
extern "C" __global__ void nc_mxfp4_hot_w2(
    const unsigned char *w2_hot,
    const nc_q8_block_dev *hot_hq,
    const nc_hot_task_dev *tasks,
    float *exp_out,
    int n_ff_exp,
    int moe_latent,
    int K_used,
    int n_tasks)
{
    int lane8 = (int)(threadIdx.x & 7u);
    int row = (int)blockIdx.x * 32 + (int)(threadIdx.x >> 3);
    int task_id = (int)blockIdx.y;
    if (row >= moe_latent || task_id >= n_tasks) return;

    nc_hot_task_dev tk = tasks[task_id];
    int n_blocks = n_ff_exp >> 5;
    size_t row_bytes = (size_t)n_blocks * 17u;
    size_t slice_bytes = (size_t)moe_latent * row_bytes;
    const unsigned char *wrow = w2_hot + (size_t)tk.slot * slice_bytes + (size_t)row * row_bytes;
    const nc_q8_block_dev *xb_row = hot_hq + (size_t)task_id * (size_t)n_blocks;

    float acc = 0.0f;
    for (int b = lane8; b < n_blocks; b += 8) {
        const unsigned char *wb = wrow + (size_t)b * 17u;
        int32_t ib = nc_mxfp4_block_dot_i32(wb + 1, &xb_row[b]);
        float sc = __fmul_rn(nc_e8m0_half_to_f32(wb[0]), xb_row[b].d);
        acc = __fadd_rn(acc, __fmul_rn((float)ib, sc));
    }

    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 4, 8));
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 2, 8));
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 1, 8));
    if (lane8 == 0) {
        size_t dst_idx = ((size_t)tk.tok_idx * (size_t)K_used + (size_t)tk.pick_k) * (size_t)moe_latent + (size_t)row;
        exp_out[dst_idx] = acc;
    }
}

__device__ __forceinline__ void nc_iq3xxs_unpack32_s8_grid(
    const unsigned char *blk, int ib, const uint32_t *grid, float *db_out, int32_t s8x4_out[8])
{
    float d = nc_f16_to_f32(nc_u16_le(blk));
    uint32_t aux = nc_u32_le(blk + 66 + 4 * ib);
    *db_out = __fmul_rn(__fmul_rn(d, __fadd_rn(0.5f, (float)(aux >> 28))), 0.5f);
    const unsigned char *qs = blk + 2 + 8 * ib;
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        uint32_t g1 = grid[qs[2 * l + 0]];
        uint32_t g2 = grid[qs[2 * l + 1]];
        uint32_t s7 = (aux >> (7 * l)) & 127u;
        uint32_t signs = s7 | ((__popc(s7) & 1) ? 128u : 0u);
        uint32_t p0 = 0u, p1 = 0u;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int m0 = (int)((g1 >> (8 * j)) & 0xFFu);
            int m1 = (int)((g2 >> (8 * j)) & 0xFFu);
            if (signs & (1u << j))       m0 = -m0;
            if (signs & (1u << (j + 4))) m1 = -m1;
            p0 |= ((uint32_t)(uint8_t)(int8_t)m0) << (8 * j);
            p1 |= ((uint32_t)(uint8_t)(int8_t)m1) << (8 * j);
        }
        s8x4_out[2 * l + 0] = (int32_t)p0;
        s8x4_out[2 * l + 1] = (int32_t)p1;
    }
}

__device__ __forceinline__ void nc_iq3xxs_unpack32_s8(
    const unsigned char *blk, int ib, float *db_out, int32_t s8x4_out[8])
{
    nc_iq3xxs_unpack32_s8_grid(blk, ib, c_nc_iq3xxs_grid, db_out, s8x4_out);
}

__device__ __forceinline__ void nc_iq3s_unpack32_s8_grid(
    const unsigned char *blk, int ib, const uint32_t *grid, float *db_out, int32_t s8x4_out[8])
{
    float d = nc_f16_to_f32(nc_u16_le(blk));
    uint8_t scb = blk[106 + (ib >> 1)];
    uint8_t nib = (ib & 1) ? (scb >> 4) : (scb & 0xFu);
    *db_out = __fmul_rn(d, (float)(1 + 2 * (int)nib));
    uint32_t hb = (uint32_t)blk[66 + ib];
    const unsigned char *qs  = blk + 2 + 8 * ib;
    const unsigned char *sgn = blk + 74 + 4 * ib;
    #pragma unroll
    for (int l = 0; l < 4; l++) {
        uint32_t g1 = grid[(uint32_t)qs[2 * l + 0] | ((hb << (8 - 2 * l)) & 256u)];
        uint32_t g2 = grid[(uint32_t)qs[2 * l + 1] | ((hb << (7 - 2 * l)) & 256u)];
        uint32_t signs = (uint32_t)sgn[l];
        uint32_t p0 = 0u, p1 = 0u;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int m0 = (int)((g1 >> (8 * j)) & 0xFFu);
            int m1 = (int)((g2 >> (8 * j)) & 0xFFu);
            if (signs & (1u << j))       m0 = -m0;
            if (signs & (1u << (j + 4))) m1 = -m1;
            p0 |= ((uint32_t)(uint8_t)(int8_t)m0) << (8 * j);
            p1 |= ((uint32_t)(uint8_t)(int8_t)m1) << (8 * j);
        }
        s8x4_out[2 * l + 0] = (int32_t)p0;
        s8x4_out[2 * l + 1] = (int32_t)p1;
    }
}

__device__ __forceinline__ void nc_iq3s_unpack32_s8(
    const unsigned char *blk, int ib, float *db_out, int32_t s8x4_out[8])
{
    nc_iq3s_unpack32_s8_grid(blk, ib, c_nc_iq3s_grid, db_out, s8x4_out);
}

__device__ __forceinline__ int32_t nc_s8x32_dot_i32(
    const int32_t w_s8x4[8], const nc_q8_block_dev *xb)
{
    const int32_t *x32 = (const int32_t *)(xb->qs);
    int32_t acc = 0;
    #pragma unroll
    for (int g = 0; g < 8; g++) acc = __dp4a(w_s8x4[g], x32[g], acc);
    return acc;
}

extern "C" __global__ void nc_iq3_xxs_hot_w1_act(
    const unsigned char *w1_hot,
    const nc_q8_block_dev *zq,
    const nc_hot_task_dev *tasks,
    float *hot_h_out,
    int moe_latent,
    int n_ff_exp,
    int n_tasks)
{
    int lane8 = (int)(threadIdx.x & 7u);
    int row = (int)blockIdx.x * 32 + (int)(threadIdx.x >> 3);
    int task_id = (int)blockIdx.y;
    if (row >= n_ff_exp || task_id >= n_tasks) return;

    nc_hot_task_dev tk = tasks[task_id];
    int n_blocks = moe_latent >> 5;
    size_t row_bytes = (size_t)(moe_latent >> 8) * 98u;
    size_t slice_bytes = (size_t)n_ff_exp * row_bytes;
    const unsigned char *wrow = w1_hot + (size_t)tk.slot * slice_bytes + (size_t)row * row_bytes;
    const nc_q8_block_dev *xb_row = zq + (size_t)tk.tok_idx * (size_t)n_blocks;

    float acc = 0.0f;
    for (int b = lane8; b < n_blocks; b += 8) {
        float db;
        int32_t ws8[8];
        nc_iq3xxs_unpack32_s8(wrow + (size_t)(b >> 3) * 98u, b & 7, &db, ws8);
        int32_t ib_dot = nc_s8x32_dot_i32(ws8, &xb_row[b]);
        float sc = __fmul_rn(db, xb_row[b].d);
        acc = __fadd_rn(acc, __fmul_rn((float)ib_dot, sc));
    }
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 4, 8));
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 2, 8));
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 1, 8));
    if (lane8 == 0) hot_h_out[(size_t)task_id * (size_t)n_ff_exp + (size_t)row] = nc_clamped_relu2_val(acc);
}

extern "C" __global__ void nc_iq3_xxs_hot_w2(
    const unsigned char *w2_hot,
    const nc_q8_block_dev *hot_hq,
    const nc_hot_task_dev *tasks,
    float *exp_out,
    int n_ff_exp,
    int moe_latent,
    int K_used,
    int n_tasks)
{
    int lane8 = (int)(threadIdx.x & 7u);
    int row = (int)blockIdx.x * 32 + (int)(threadIdx.x >> 3);
    int task_id = (int)blockIdx.y;
    if (row >= moe_latent || task_id >= n_tasks) return;

    nc_hot_task_dev tk = tasks[task_id];
    int n_blocks = n_ff_exp >> 5;
    size_t row_bytes = (size_t)(n_ff_exp >> 8) * 98u;
    size_t slice_bytes = (size_t)moe_latent * row_bytes;
    const unsigned char *wrow = w2_hot + (size_t)tk.slot * slice_bytes + (size_t)row * row_bytes;
    const nc_q8_block_dev *xb_row = hot_hq + (size_t)task_id * (size_t)n_blocks;

    float acc = 0.0f;
    for (int b = lane8; b < n_blocks; b += 8) {
        float db;
        int32_t ws8[8];
        nc_iq3xxs_unpack32_s8(wrow + (size_t)(b >> 3) * 98u, b & 7, &db, ws8);
        int32_t ib_dot = nc_s8x32_dot_i32(ws8, &xb_row[b]);
        float sc = __fmul_rn(db, xb_row[b].d);
        acc = __fadd_rn(acc, __fmul_rn((float)ib_dot, sc));
    }
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 4, 8));
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 2, 8));
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 1, 8));
    if (lane8 == 0) {
        size_t dst_idx = ((size_t)tk.tok_idx * (size_t)K_used + (size_t)tk.pick_k) * (size_t)moe_latent + (size_t)row;
        exp_out[dst_idx] = acc;
    }
}

extern "C" __global__ void nc_iq3_s_hot_w1_act(
    const unsigned char *w1_hot,
    const nc_q8_block_dev *zq,
    const nc_hot_task_dev *tasks,
    float *hot_h_out,
    int moe_latent,
    int n_ff_exp,
    int n_tasks)
{
    int lane8 = (int)(threadIdx.x & 7u);
    int row = (int)blockIdx.x * 32 + (int)(threadIdx.x >> 3);
    int task_id = (int)blockIdx.y;
    if (row >= n_ff_exp || task_id >= n_tasks) return;

    nc_hot_task_dev tk = tasks[task_id];
    int n_blocks = moe_latent >> 5;
    size_t row_bytes = (size_t)(moe_latent >> 8) * 110u;
    size_t slice_bytes = (size_t)n_ff_exp * row_bytes;
    const unsigned char *wrow = w1_hot + (size_t)tk.slot * slice_bytes + (size_t)row * row_bytes;
    const nc_q8_block_dev *xb_row = zq + (size_t)tk.tok_idx * (size_t)n_blocks;

    float acc = 0.0f;
    for (int b = lane8; b < n_blocks; b += 8) {
        float db;
        int32_t ws8[8];
        nc_iq3s_unpack32_s8(wrow + (size_t)(b >> 3) * 110u, b & 7, &db, ws8);
        int32_t ib_dot = nc_s8x32_dot_i32(ws8, &xb_row[b]);
        float sc = __fmul_rn(db, xb_row[b].d);
        acc = __fadd_rn(acc, __fmul_rn((float)ib_dot, sc));
    }
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 4, 8));
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 2, 8));
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 1, 8));
    if (lane8 == 0) hot_h_out[(size_t)task_id * (size_t)n_ff_exp + (size_t)row] = nc_clamped_relu2_val(acc);
}

extern "C" __global__ void nc_iq3_s_hot_w2(
    const unsigned char *w2_hot,
    const nc_q8_block_dev *hot_hq,
    const nc_hot_task_dev *tasks,
    float *exp_out,
    int n_ff_exp,
    int moe_latent,
    int K_used,
    int n_tasks)
{
    int lane8 = (int)(threadIdx.x & 7u);
    int row = (int)blockIdx.x * 32 + (int)(threadIdx.x >> 3);
    int task_id = (int)blockIdx.y;
    if (row >= moe_latent || task_id >= n_tasks) return;

    nc_hot_task_dev tk = tasks[task_id];
    int n_blocks = n_ff_exp >> 5;
    size_t row_bytes = (size_t)(n_ff_exp >> 8) * 110u;
    size_t slice_bytes = (size_t)moe_latent * row_bytes;
    const unsigned char *wrow = w2_hot + (size_t)tk.slot * slice_bytes + (size_t)row * row_bytes;
    const nc_q8_block_dev *xb_row = hot_hq + (size_t)task_id * (size_t)n_blocks;

    float acc = 0.0f;
    for (int b = lane8; b < n_blocks; b += 8) {
        float db;
        int32_t ws8[8];
        nc_iq3s_unpack32_s8(wrow + (size_t)(b >> 3) * 110u, b & 7, &db, ws8);
        int32_t ib_dot = nc_s8x32_dot_i32(ws8, &xb_row[b]);
        float sc = __fmul_rn(db, xb_row[b].d);
        acc = __fadd_rn(acc, __fmul_rn((float)ib_dot, sc));
    }
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 4, 8));
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 2, 8));
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 1, 8));
    if (lane8 == 0) {
        size_t dst_idx = ((size_t)tk.tok_idx * (size_t)K_used + (size_t)tk.pick_k) * (size_t)moe_latent + (size_t)row;
        exp_out[dst_idx] = acc;
    }
}

// Deterministic top-K combination in k = 0..K_used-1 winner order
extern "C" __global__ void nc_moe_combine_topk(
    const float *exp_out,
    const float *weights,
    float *routed_lat_out,
    int K_used,
    int moe_latent,
    int T)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = T * moe_latent;
    if (idx >= total) return;
    int t = idx / moe_latent;
    int d = idx - t * moe_latent;

    const float *wt = weights + (size_t)t * (size_t)K_used;
    const float *et = exp_out + (size_t)t * (size_t)K_used * (size_t)moe_latent + (size_t)d;
    float acc = 0.0f;
    for (int k = 0; k < K_used; k++) {
        acc = __fadd_rn(acc, __fmul_rn(wt[k], et[(size_t)k * (size_t)moe_latent]));
    }
    routed_lat_out[idx] = acc;
}

// -----------------------------------------------------------------------------
// 7. Milestone 4: Static 256K/1M FP8 (E4M3FN) Sparse-MQA + DSA Indexer Kernels
// -----------------------------------------------------------------------------

// Smallest power of two >= amax / 448.0f, with 0.0f on an all-zero group
// (Mistral vLLM mistral.py:605-615 sets omitted amax floor to 0.0).
__device__ __forceinline__ float nc_fp8_group_scale(float amax) {
    float q = __fdiv_rn(amax, 448.0f);
    uint32_t qb = __float_as_uint(q);
    uint32_t sb = (qb + 0x007fffffu) & 0x7f800000u;
    return __uint_as_float(sb);
}

// Exact OCP E4M3FN -> FP32 conversion (bias 7, max normal 448.0 = 0x7E, 0x7F = NaN).
__device__ __forceinline__ float nc_e4m3fn_to_f32(uint8_t b) {
    uint32_t sign = ((uint32_t)(b & 0x80u)) << 24;
    uint32_t em   = (uint32_t)(b & 0x7Fu);
    if (em == 0u)    return __uint_as_float(sign);
    if (em == 0x7Fu) return __uint_as_float(sign | 0x7FC00000u);
    uint32_t e = em >> 3;
    uint32_t m = em & 7u;
    if (e == 0u) {
        int se = 1;
        while ((m & 8u) == 0u) {
            m <<= 1;
            se--;
        }
        uint32_t fexp  = (uint32_t)(se + 120);
        uint32_t fmant = (m & 7u) << 20;
        return __uint_as_float(sign | (fexp << 23) | fmant);
    }
    uint32_t fexp  = e + 120u;
    uint32_t fmant = m << 20;
    return __uint_as_float(sign | (fexp << 23) | fmant);
}

// Exact FP32 -> OCP E4M3FN conversion with clamp to [-448, 448] and IEEE ties-to-even.
__device__ __forceinline__ uint8_t nc_f32_to_e4m3fn(float x) {
    uint32_t bits  = __float_as_uint(x);
    uint8_t  sign  = (uint8_t)((bits >> 24) & 0x80u);
    uint32_t abs_b = bits & 0x7FFFFFFFu;
    if (abs_b > 0x7F800000u)  return (uint8_t)(sign | 0x7Fu); // NaN
    if (abs_b >= 0x43E00000u) return (uint8_t)(sign | 0x7Eu); // clamp |x| >= 448.0f

    int fexp = (int)((abs_b >> 23) & 0xFFu) - 127;
    if (fexp < -10) return sign; // |x| < 2^-10 rounds to +-0

    if (fexp < -6) {
        // Subnormal E4M3FN range [2^-10, 2^-6): spacing 2^-9
        uint32_t fmant = (abs_b & 0x007FFFFFu) | 0x00800000u;
        int shift = 14 - fexp; // 21..24
        uint32_t q    = fmant >> shift;
        uint32_t rem  = fmant & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (q & 1u))) q++;
        return (uint8_t)(sign | (uint8_t)q); // q == 8 carries cleanly into 0x08 (2^-6)
    }

    uint32_t e8   = (uint32_t)(fexp + 7);
    uint32_t frac = abs_b & 0x007FFFFFu;
    uint32_t m8   = frac >> 20;
    uint32_t rem  = frac & 0x000FFFFFu;
    if (rem > 0x00080000u || (rem == 0x00080000u && (m8 & 1u))) {
        m8++;
        if (m8 == 8u) {
            m8 = 0u;
            e8++;
        }
    }
    uint32_t em = (e8 << 3) | m8;
    if (em > 0x7Eu) em = 0x7Eu;
    return (uint8_t)(sign | (uint8_t)em);
}

// Affine LayerNorm (mean, population variance, eps, BF16 weight and BF16 bias)
extern "C" __global__ void nc_layernorm_rows(
    const float *x_in,
    const uint16_t *w_bf16,
    const uint16_t *b_bf16,
    float *x_out,
    float eps,
    int C,
    int T)
{
    __shared__ double sm_part[256];
    __shared__ float  sm_mean;
    __shared__ float  sm_inv;
    int t   = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (t >= T) return;

    const float *xi = x_in + (size_t)t * (size_t)C;
    double s1 = 0.0;
    for (int c = tid; c < C; c += 256) {
        s1 = __dadd_rn(s1, (double)xi[c]);
    }
    sm_part[tid] = s1;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int i = 0; i < 256; i++) tot = __dadd_rn(tot, sm_part[i]);
        sm_mean = __double2float_rn(__ddiv_rn(tot, (double)C));
    }
    __syncthreads();

    float mean = sm_mean;
    double s2 = 0.0;
    for (int c = tid; c < C; c += 256) {
        double df = (double)__fsub_rn(xi[c], mean);
        s2 = __dadd_rn(s2, __dmul_rn(df, df));
    }
    sm_part[tid] = s2;
    __syncthreads();
    if (tid == 0) {
        double tot2 = 0.0;
        for (int i = 0; i < 256; i++) tot2 = __dadd_rn(tot2, sm_part[i]);
        float var = __double2float_rn(__ddiv_rn(tot2, (double)C));
        sm_inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(var, eps)));
    }
    __syncthreads();

    float inv = sm_inv;
    float *xo = x_out + (size_t)t * (size_t)C;
    for (int c = tid; c < C; c += 256) {
        float n = __fmul_rn(__fsub_rn(xi[c], mean), inv);
        xo[c] = __fadd_rn(__fmul_rn(n, nc_bf16_to_f32(w_bf16[c])),
                          nc_bf16_to_f32(b_bf16[c]));
    }
}

// Fused FP8 (E4M3FN) group-128 quantizer & cache store for Main MQA K/V + DSA Indexer K
extern "C" __global__ void nc_mqa_store_fp8(
    const float *k_in,
    const float *v_in,
    const float *idx_k_in,
    unsigned char *k_fp8_cache,
    unsigned char *v_fp8_cache,
    float *kv_scales_cache,
    unsigned char *idx_k_fp8_cache,
    float *idx_k_scale_cache,
    int head_dim,
    int idx_dim,
    int pos,
    int T)
{
    __shared__ float sm_abs[256];
    __shared__ float sm_sc[5];
    __shared__ float sm_isc[5];

    int t   = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (t >= T) return;

    int gw = head_dim < 128 ? head_dim : 128;
    const float *kt  = k_in + (size_t)t * (size_t)head_dim;
    const float *vt  = v_in + (size_t)t * (size_t)head_dim;
    const float *ikt = idx_k_in + (size_t)t * (size_t)idx_dim;

    sm_abs[tid] = (tid < head_dim) ? fabsf(kt[tid]) : 0.0f;
    __syncthreads();
    if (tid == 0) {
        float a0 = 0.0f, a1 = 0.0f;
        for (int i = 0; i < gw; i++) if (sm_abs[i] > a0) a0 = sm_abs[i];
        for (int i = gw; i < head_dim; i++) if (sm_abs[i] > a1) a1 = sm_abs[i];
        sm_sc[0]  = nc_fp8_group_scale(a0);
        sm_sc[1]  = (head_dim > gw) ? nc_fp8_group_scale(a1) : 0.0f;
        sm_isc[0] = (sm_sc[0] != 0.0f) ? __fdiv_rn(1.0f, sm_sc[0]) : 0.0f;
        sm_isc[1] = (sm_sc[1] != 0.0f) ? __fdiv_rn(1.0f, sm_sc[1]) : 0.0f;
    }
    __syncthreads();

    sm_abs[tid] = (tid < head_dim) ? fabsf(vt[tid]) : 0.0f;
    __syncthreads();
    if (tid == 0) {
        float a0 = 0.0f, a1 = 0.0f;
        for (int i = 0; i < gw; i++) if (sm_abs[i] > a0) a0 = sm_abs[i];
        for (int i = gw; i < head_dim; i++) if (sm_abs[i] > a1) a1 = sm_abs[i];
        sm_sc[2]  = nc_fp8_group_scale(a0);
        sm_sc[3]  = (head_dim > gw) ? nc_fp8_group_scale(a1) : 0.0f;
        sm_isc[2] = (sm_sc[2] != 0.0f) ? __fdiv_rn(1.0f, sm_sc[2]) : 0.0f;
        sm_isc[3] = (sm_sc[3] != 0.0f) ? __fdiv_rn(1.0f, sm_sc[3]) : 0.0f;
    }
    __syncthreads();

    sm_abs[tid] = (tid < idx_dim) ? fabsf(ikt[tid]) : 0.0f;
    __syncthreads();
    if (tid == 0) {
        float ai = 0.0f;
        for (int i = 0; i < idx_dim; i++) if (sm_abs[i] > ai) ai = sm_abs[i];
        sm_sc[4]  = nc_fp8_group_scale(ai);
        sm_isc[4] = (sm_sc[4] != 0.0f) ? __fdiv_rn(1.0f, sm_sc[4]) : 0.0f;
    }
    __syncthreads();

    size_t row_pos = (size_t)(pos + t);
    if (tid < 4) {
        kv_scales_cache[row_pos * 4u + (size_t)tid] = sm_sc[tid];
    }
    if (tid == 0) {
        idx_k_scale_cache[row_pos] = sm_sc[4];
    }
    for (int d = tid; d < head_dim; d += 256) {
        int g = (d >= gw) ? 1 : 0;
        k_fp8_cache[row_pos * (size_t)head_dim + (size_t)d] =
            nc_f32_to_e4m3fn(__fmul_rn(kt[d], sm_isc[g]));
        v_fp8_cache[row_pos * (size_t)head_dim + (size_t)d] =
            nc_f32_to_e4m3fn(__fmul_rn(vt[d], sm_isc[2 + g]));
    }
    for (int d = tid; d < idx_dim; d += 256) {
        idx_k_fp8_cache[row_pos * (size_t)idx_dim + (size_t)d] =
            nc_f32_to_e4m3fn(__fmul_rn(ikt[d], sm_isc[4]));
    }
}

// Quantize DSA Indexer query heads [n_q, idx_heads, idx_dim] to E4M3FN and fold
// query scales * 1/sqrt(idx_heads * idx_dim) into signed head weights w_scaled.
extern "C" __global__ void nc_dsa_prep_q_fp8(
    const float *q_idx_raw,
    const float *w_idx_raw,
    float *q_e4m3_out,
    float *w_scaled_out,
    int idx_heads,
    int idx_dim,
    int n_q)
{
    __shared__ float sm_abs[256];
    __shared__ float sm_iqs;

    int qr  = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (qr >= n_q) return;

    float inv_sqrt = __fdiv_rn(1.0f, __fsqrt_rn((float)(idx_heads * idx_dim)));
    for (int h = 0; h < idx_heads; h++) {
        const float *qh = q_idx_raw + ((size_t)qr * (size_t)idx_heads + (size_t)h) * (size_t)idx_dim;
        float *qo       = q_e4m3_out + ((size_t)qr * (size_t)idx_heads + (size_t)h) * (size_t)idx_dim;

        sm_abs[tid] = (tid < idx_dim) ? fabsf(qh[tid]) : 0.0f;
        __syncthreads();
        if (tid == 0) {
            float am = 0.0f;
            for (int i = 0; i < idx_dim; i++) if (sm_abs[i] > am) am = sm_abs[i];
            float qs = nc_fp8_group_scale(am);
            sm_iqs = (qs != 0.0f) ? __fdiv_rn(1.0f, qs) : 0.0f;
            float a_h = __fmul_rn(w_idx_raw[(size_t)qr * (size_t)idx_heads + (size_t)h], inv_sqrt);
            w_scaled_out[(size_t)qr * (size_t)idx_heads + (size_t)h] = __fmul_rn(a_h, qs);
        }
        __syncthreads();

        float iqs = sm_iqs;
        for (int d = tid; d < idx_dim; d += 256) {
            uint8_t qb = nc_f32_to_e4m3fn(__fmul_rn(qh[d], iqs));
            qo[d] = nc_e4m3fn_to_f32(qb);
        }
        __syncthreads();
    }
}

// Parallel DSA Indexer score scan over s = 0..max_slen-1 for up to 16 causal queries
// in one single pass over idx_k_fp8_cache (8 warps = 8 keys / CTA).
extern "C" __global__ void nc_dsa_score_keys(
    const float *q_e4m3_batch,
    const float *w_scaled_batch,
    const unsigned char *idx_k_fp8_cache,
    const float *idx_k_scale_cache,
    float *scores_batch,
    int idx_heads,
    int idx_dim,
    int base_slen,
    int scores_stride,
    int nbq)
{
    __shared__ float sm_q[16 * 512];
    __shared__ float sm_w[16 * 8];

    int lane = (int)threadIdx.x; // 0..31
    int warp = (int)threadIdx.y; // 0..7
    int tid  = warp * 32 + lane;

    int qtot = idx_heads * idx_dim;
    int tot_q = nbq * qtot;
    for (int i = tid; i < tot_q; i += 256) sm_q[i] = q_e4m3_batch[i];
    int tot_w = nbq * idx_heads;
    for (int i = tid; i < tot_w; i += 256) sm_w[i] = w_scaled_batch[i];
    __syncthreads();

    int max_slen = base_slen + nbq - 1;
    int s = (int)blockIdx.x * 8 + warp;
    if (s >= max_slen) return;

    float ks = idx_k_scale_cache[s];
    if (ks == 0.0f) {
        if (lane == 0) {
            for (int qb = 0; qb < nbq; qb++) {
                if (s < base_slen + qb) {
                    scores_batch[(size_t)qb * (size_t)scores_stride + (size_t)s] = 0.0f;
                }
            }
        }
        return;
    }

    const unsigned char *krow = idx_k_fp8_cache + (size_t)s * (size_t)idx_dim;
    float kf[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    int ck = (idx_dim + 31) >> 5;
    #pragma unroll
    for (int c = 0; c < 4; c++) {
        int d = c * 32 + lane;
        if (c < ck && d < idx_dim) kf[c] = nc_e4m3fn_to_f32(krow[d]);
    }

    for (int qb = 0; qb < nbq; qb++) {
        if (s >= base_slen + qb) continue;
        const float *q_row = sm_q + qb * qtot;
        const float *w_row = sm_w + qb * idx_heads;
        float tot = 0.0f;
        for (int h = 0; h < idx_heads; h++) {
            const float *qh = q_row + h * idx_dim;
            float dot = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; c++) {
                int d = c * 32 + lane;
                if (c < ck && d < idx_dim) dot = __fadd_rn(dot, __fmul_rn(qh[d], kf[c]));
            }
            dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 16));
            dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 8));
            dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 4));
            dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 2));
            dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 1));
            if (lane == 0 && dot > 0.0f) {
                tot = __fadd_rn(tot, __fmul_rn(w_row[h], dot));
            }
        }
        if (lane == 0) {
            scores_batch[(size_t)qb * (size_t)scores_stride + (size_t)s] = __fmul_rn(tot, ks);
        }
    }
}

__device__ __forceinline__ uint32_t nc_float_to_ord_u32(float x) {
    if (x == 0.0f) return 0x80000000u;
    uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
}

// Deterministic O(N) 4-pass IEEE-754 radix top-K selector emitting K_top keys
// sorted in strictly ascending position order with lowest-index tie-breaking.
// Launches 1 CTA per query in the causal query tile (blockIdx.x = 0..nbq-1).
extern "C" __global__ void nc_dsa_topk_select(
    const float *scores_batch,
    int32_t *sel_batch,
    int base_slen,
    int scores_stride,
    int K_top)
{
    __shared__ uint32_t sm_hist[256];
    __shared__ uint32_t sm_prefix;
    __shared__ uint32_t sm_mask;
    __shared__ int      sm_rem_k;
    __shared__ uint32_t sm_gt[8];
    __shared__ uint32_t sm_eq[8];

    int qb   = (int)blockIdx.x;
    int tid  = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;

    int seq_len = base_slen + qb;
    const float *scores = scores_batch + (size_t)qb * (size_t)scores_stride;
    int32_t *sel_out    = sel_batch + (size_t)qb * (size_t)K_top;

    if (seq_len <= K_top) {
        for (int s = tid; s < seq_len; s += 256) sel_out[s] = s;
        return;
    }

    if (tid == 0) {
        sm_prefix = 0u;
        sm_mask   = 0u;
        sm_rem_k  = K_top;
    }
    __syncthreads();

    for (int pass = 0; pass < 4; pass++) {
        int shift = 24 - 8 * pass;
        uint32_t pref = sm_prefix;
        uint32_t msk  = sm_mask;
        sm_hist[tid] = 0u;
        __syncthreads();

        for (int s = tid; s < seq_len; s += 256) {
            uint32_t ord = nc_float_to_ord_u32(scores[s]);
            if ((ord & msk) == pref) {
                atomicAdd(&sm_hist[(ord >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            int rem = sm_rem_k;
            uint32_t chosen = 0u;
            for (int b = 255; b >= 0; b--) {
                int cnt = (int)sm_hist[b];
                if (cnt >= rem) {
                    chosen = (uint32_t)b;
                    break;
                }
                rem -= cnt;
            }
            sm_rem_k  = rem;
            sm_prefix = pref | (chosen << shift);
            sm_mask   = msk  | (0xFFu << shift);
        }
        __syncthreads();
    }

    uint32_t cutoff_ord = sm_prefix;
    int ties_left = sm_rem_k;
    int out_pos = 0;

    for (int s0 = 0; s0 < seq_len; s0 += 256) {
        int s = s0 + tid;
        bool gt = false, eq = false;
        if (s < seq_len) {
            uint32_t ord = nc_float_to_ord_u32(scores[s]);
            gt = (ord > cutoff_ord);
            eq = (ord == cutoff_ord);
        }
        if (!__syncthreads_or(gt || eq)) continue;

        uint32_t gmask = __ballot_sync(0xffffffffu, gt);
        uint32_t emask = __ballot_sync(0xffffffffu, eq);
        if (lane == 0) {
            sm_gt[warp] = gmask;
            sm_eq[warp] = emask;
        }
        __syncthreads();

        if (tid == 0) {
            for (int w = 0; w < 8; w++) {
                uint32_t gm = sm_gt[w];
                uint32_t em = (ties_left > 0) ? sm_eq[w] : 0u;
                uint32_t cm = gm | em;
                while (cm != 0u) {
                    int bit = __ffs((int)cm) - 1;
                    uint32_t mbit = 1u << bit;
                    cm &= ~mbit;
                    if (gm & mbit) {
                        sel_out[out_pos++] = s0 + w * 32 + bit;
                    } else if (ties_left > 0) {
                        sel_out[out_pos++] = s0 + w * 32 + bit;
                        ties_left--;
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Gathered FP8 (E4M3FN) Sparse-MQA Attention over <= idx_topk (2048) keys
extern "C" __global__ void nc_mqa_sparse_attn(
    const float *q_in,
    const unsigned char *k_fp8_cache,
    const unsigned char *v_fp8_cache,
    const float *kv_scales_cache,
    const int32_t *sel_keys,
    float *attn_out,
    int n_head,
    int head_dim,
    int idx_topk,
    int pos,
    int T)
{
    extern __shared__ float sm_scores[];
    __shared__ float sm_wmax[8];
    __shared__ float sm_gmax;
    __shared__ float sm_inv_sum;

    int h    = (int)blockIdx.x;
    int t    = (int)blockIdx.y;
    int tid  = (int)threadIdx.x; // 0..255
    int warp = tid >> 5;
    int lane = tid & 31;
    if (h >= n_head || t >= T) return;

    int seq_len    = pos + t + 1;
    bool is_sparse = (seq_len > idx_topk);
    int n_keys     = is_sparse ? idx_topk : seq_len;
    int gw         = head_dim < 128 ? head_dim : 128;
    float scale    = __fdiv_rn(1.0f, __fsqrt_rn((float)head_dim));

    const float *qh = q_in + ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)head_dim;
    const int32_t *tkeys = sel_keys + (size_t)t * (size_t)idx_topk;

    // Phase 1: 8 warps compute Q.K^T * scale over the <= 2048 selected FP8 keys
    float local_max = -1e38f;
    for (int i = warp; i < n_keys; i += 8) {
        int tau = is_sparse ? tkeys[i] : i;
        const unsigned char *kt = k_fp8_cache + (size_t)tau * (size_t)head_dim;
        float ks0 = kv_scales_cache[(size_t)tau * 4u + 0u];
        float ks1 = kv_scales_cache[(size_t)tau * 4u + 1u];

        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            float kv = __fmul_rn(nc_e4m3fn_to_f32(kt[d]), (d >= gw) ? ks1 : ks0);
            dot = __fadd_rn(dot, __fmul_rn(qh[d], kv));
        }
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 16));
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 8));
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 4));
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 2));
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 1));
        if (lane == 0) {
            float sc = __fmul_rn(dot, scale);
            sm_scores[i] = sc;
            if (sc > local_max) local_max = sc;
        }
    }
    if (lane == 0) sm_wmax[warp] = local_max;
    __syncthreads();

    if (tid == 0) {
        float gm = sm_wmax[0];
        for (int w = 1; w < 8; w++) if (sm_wmax[w] > gm) gm = sm_wmax[w];
        sm_gmax = gm;
    }
    __syncthreads();

    // Phase 2: exp(score - max) and exact ascending-sequence softmax denominator
    float gm = sm_gmax;
    for (int i = tid; i < n_keys; i += 256) {
        sm_scores[i] = nc_p_expf(__fsub_rn(sm_scores[i], gm));
    }
    __syncthreads();

    if (tid == 0) {
        double zsum = 0.0;
        for (int i = 0; i < n_keys; i++) zsum = __dadd_rn(zsum, (double)sm_scores[i]);
        sm_inv_sum = __fdiv_rn(1.0f, __double2float_rn(zsum));
    }
    __syncthreads();

    // Phase 3: Coalesced FP8 value dequantization & weighted accumulation
    float inv_z = sm_inv_sum;
    float *odst = attn_out + ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)head_dim;
    for (int d = tid; d < head_dim; d += 256) {
        int vg = (d >= gw) ? 3 : 2;
        float acc = 0.0f;
        for (int i = 0; i < n_keys; i++) {
            int tau = is_sparse ? tkeys[i] : i;
            float vs = kv_scales_cache[(size_t)tau * 4u + (size_t)vg];
            float vv = __fmul_rn(nc_e4m3fn_to_f32(v_fp8_cache[(size_t)tau * (size_t)head_dim + (size_t)d]), vs);
            acc = __fadd_rn(acc, __fmul_rn(sm_scores[i], vv));
        }
        odst[d] = __fmul_rn(acc, inv_z);
    }
}

// -----------------------------------------------------------------------------
// 8. Milestone 5: Depth-3 MTP Input Fusion & Unrounded BF16 KV + DSA Kernels
// -----------------------------------------------------------------------------

__device__ __forceinline__ uint16_t nc_f32_to_bf16_rne(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    u += 0x00007FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

// Fuses [RMSNorm(tok_embd[tok], enorm) ; RMSNorm(h_src, hnorm)] into cat_out[T, 2*D]
// with embedding FIRST and hidden SECOND (Mistral NemoChonk mtp.py:104-117).
extern "C" __global__ void nc_mtp_prep_concat(
    const int32_t *toks,
    const int32_t *h_rows,
    const unsigned char *emb,
    int emb_type,
    const float *target_h,
    const float *pend_h,
    const float *chain_h,
    const uint16_t *enorm_bf16,
    const uint16_t *hnorm_bf16,
    float *cat_out,
    float eps,
    int D,
    int T)
{
    __shared__ double sm_part[256];
    __shared__ float  sm_inv;
    int t   = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (t >= T) return;

    int32_t tok = toks[t];
    float *co_e = cat_out + (size_t)t * 2u * (size_t)D;
    float *co_h = co_e + D;

    // 1. RMSNorm(tok_embd[tok], enorm) -> cat_out[t, 0..D-1]
    double ss_e = 0.0;
    for (int d = tid; d < D; d += 256) {
        double vd = (double)nc_emb_elem_val(emb, emb_type, tok, D, d);
        ss_e = __dadd_rn(ss_e, __dmul_rn(vd, vd));
    }
    sm_part[tid] = ss_e;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int i = 0; i < 256; i++) tot = __dadd_rn(tot, sm_part[i]);
        float mean_sq = __double2float_rn(__ddiv_rn(tot, (double)D));
        sm_inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean_sq, eps)));
    }
    __syncthreads();
    float inv_e = sm_inv;
    for (int d = tid; d < D; d += 256) {
        float ev = nc_emb_elem_val(emb, emb_type, tok, D, d);
        co_e[d] = __fmul_rn(__fmul_rn(ev, inv_e), nc_bf16_to_f32(enorm_bf16[d]));
    }
    __syncthreads();

    // 2. RMSNorm(h_src, hnorm) -> cat_out[t, D..2*D-1]
    int hr = h_rows[t];
    const float *hs = (hr >= 0) ? (target_h + (size_t)hr * (size_t)D)
                    : (hr == -1) ? pend_h : chain_h;
    double ss_h = 0.0;
    for (int d = tid; d < D; d += 256) {
        double vd = (double)hs[d];
        ss_h = __dadd_rn(ss_h, __dmul_rn(vd, vd));
    }
    sm_part[tid] = ss_h;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int i = 0; i < 256; i++) tot = __dadd_rn(tot, sm_part[i]);
        float mean_sq = __double2float_rn(__ddiv_rn(tot, (double)D));
        sm_inv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(mean_sq, eps)));
    }
    __syncthreads();
    float inv_h = sm_inv;
    for (int d = tid; d < D; d += 256) {
        co_h[d] = __fmul_rn(__fmul_rn(hs[d], inv_h), nc_bf16_to_f32(hnorm_bf16[d]));
    }
}

// Stores unrounded BF16 main K/V (mtp.dsa.fp8_kv_cache = false) alongside
// FP8 DSA Indexer key + scale so MTP operates at full 256K/1M context.
extern "C" __global__ void nc_mtp_mqa_store_bf16(
    const float *k_in,
    const float *v_in,
    const float *idx_k_ln,
    uint16_t *k_bf16_cache,
    uint16_t *v_bf16_cache,
    unsigned char *idx_k_fp8_cache,
    float *idx_k_scale_cache,
    int head_dim,
    int idx_dim,
    int pos,
    int T)
{
    __shared__ float sm_abs[256];
    __shared__ float sm_inv_sc;
    int t   = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (t >= T) return;

    int p = pos + t;
    const float *kr = k_in + (size_t)t * (size_t)head_dim;
    const float *vr = v_in + (size_t)t * (size_t)head_dim;
    uint16_t *kdst  = k_bf16_cache + (size_t)p * (size_t)head_dim;
    uint16_t *vdst  = v_bf16_cache + (size_t)p * (size_t)head_dim;
    for (int d = tid; d < head_dim; d += 256) {
        kdst[d] = nc_f32_to_bf16_rne(kr[d]);
        vdst[d] = nc_f32_to_bf16_rne(vr[d]);
    }

    const float *ikr = idx_k_ln + (size_t)t * (size_t)idx_dim;
    sm_abs[tid] = (tid < idx_dim) ? fabsf(ikr[tid]) : 0.0f;
    __syncthreads();
    if (tid == 0) {
        float am = 0.0f;
        for (int i = 0; i < idx_dim; i++) if (sm_abs[i] > am) am = sm_abs[i];
        float sc = nc_fp8_group_scale(am);
        idx_k_scale_cache[p] = sc;
        sm_inv_sc = (sc != 0.0f) ? __fdiv_rn(1.0f, sc) : 0.0f;
    }
    __syncthreads();
    float isc = sm_inv_sc;
    unsigned char *ik_dst = idx_k_fp8_cache + (size_t)p * (size_t)idx_dim;
    for (int d = tid; d < idx_dim; d += 256) {
        ik_dst[d] = nc_f32_to_e4m3fn(__fmul_rn(ikr[d], isc));
    }
}

extern "C" __global__ void nc_mtp_mqa_attn_bf16(
    const float *q_in,
    const uint16_t *k_bf16_cache,
    const uint16_t *v_bf16_cache,
    const int32_t *sel_keys,
    float *attn_out,
    int n_head,
    int head_dim,
    int idx_topk,
    int pos,
    int T)
{
    extern __shared__ float sm_scores[];
    __shared__ float sm_wmax[8];
    __shared__ float sm_gmax;
    __shared__ float sm_inv_sum;

    int h    = (int)blockIdx.x;
    int t    = (int)blockIdx.y;
    int tid  = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    if (h >= n_head || t >= T) return;

    int seq_len    = pos + t + 1;
    bool is_sparse = (seq_len > idx_topk);
    int n_keys     = is_sparse ? idx_topk : seq_len;
    float scale    = __fdiv_rn(1.0f, __fsqrt_rn((float)head_dim));

    const float *qh = q_in + ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)head_dim;
    const int32_t *tkeys = sel_keys + (size_t)t * (size_t)idx_topk;

    float local_max = -1e38f;
    for (int i = warp; i < n_keys; i += 8) {
        int tau = is_sparse ? tkeys[i] : i;
        const uint16_t *kt = k_bf16_cache + (size_t)tau * (size_t)head_dim;
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            dot = __fadd_rn(dot, __fmul_rn(qh[d], nc_bf16_to_f32(kt[d])));
        }
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 16));
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 8));
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 4));
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 2));
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 1));
        if (lane == 0) {
            float sc = __fmul_rn(dot, scale);
            sm_scores[i] = sc;
            if (sc > local_max) local_max = sc;
        }
    }
    if (lane == 0) sm_wmax[warp] = local_max;
    __syncthreads();

    if (tid == 0) {
        float gm = sm_wmax[0];
        for (int w = 1; w < 8; w++) if (sm_wmax[w] > gm) gm = sm_wmax[w];
        sm_gmax = gm;
    }
    __syncthreads();

    float gm = sm_gmax;
    for (int i = tid; i < n_keys; i += 256) {
        sm_scores[i] = nc_p_expf(__fsub_rn(sm_scores[i], gm));
    }
    __syncthreads();

    if (tid == 0) {
        double zsum = 0.0;
        for (int i = 0; i < n_keys; i++) zsum = __dadd_rn(zsum, (double)sm_scores[i]);
        sm_inv_sum = __fdiv_rn(1.0f, __double2float_rn(zsum));
    }
    __syncthreads();

    float inv_z = sm_inv_sum;
    float *odst = attn_out + ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)head_dim;
    for (int d = tid; d < head_dim; d += 256) {
        float acc = 0.0f;
        for (int i = 0; i < n_keys; i++) {
            int tau = is_sparse ? tkeys[i] : i;
            float vv = nc_bf16_to_f32(v_bf16_cache[(size_t)tau * (size_t)head_dim + (size_t)d]);
            acc = __fadd_rn(acc, __fmul_rn(sm_scores[i], vv));
        }
        odst[d] = __fmul_rn(acc, inv_z);
    }
}

// -----------------------------------------------------------------------------
// 9. Fast sm_120 Tensor Core, Coalesced __dp4a & Pure-FP32 Kernels
// -----------------------------------------------------------------------------

typedef struct {
    int32_t slot;
    int32_t task0;
    int32_t n_cols;
    int32_t pad;
} nc_hot_tile_dev;

__device__ __forceinline__ float nc_f16_hw(uint16_t h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

__device__ __forceinline__ float nc_fast_expf(float x) {
    if (!(x == x)) return x;
    if (x > 88.722839f) return __uint_as_float(0x7F800000u);
    if (x < -103.97208f) return 0.0f;
    float kf = nearbyintf(x * 1.4426950408889634f);
    int k = (int)kf;
    float r = fmaf(-kf, 6.93145751953125e-1f, x);
    r = fmaf(-kf, 1.428606765330187e-6f, r);
    float p = 1.9875691500e-4f;
    p = fmaf(p, r, 1.3981999507e-3f);
    p = fmaf(p, r, 8.3334519073e-3f);
    p = fmaf(p, r, 4.1665795894e-2f);
    p = fmaf(p, r, 1.6666665459e-1f);
    p = fmaf(p, r, 5.0000001201e-1f);
    p = fmaf(p, r, 1.0f);
    p = fmaf(p, r, 1.0f);
    return ldexpf(p, k);
}

__device__ __forceinline__ float nc_fast_tanhf(float x) {
    if (x > 10.0f) return 1.0f;
    if (x < -10.0f) return -1.0f;
    if (fabsf(x) < 1e-4f) return x * (1.0f - x * x * (1.0f / 3.0f));
    float e = nc_fast_expf(2.0f * x);
    return (e - 1.0f) / (e + 1.0f);
}

__device__ __forceinline__ float nc_fast_silu(float x) {
    return x / (1.0f + nc_fast_expf(-x));
}

__device__ __forceinline__ float nc_fast_sigmoid(float x) {
    return 1.0f / (1.0f + nc_fast_expf(-x));
}

__device__ __forceinline__ float nc_fast_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return nc_fast_expf(x);
    return log1pf(nc_fast_expf(x));
}

__device__ __forceinline__ float nc_fast_crelu2(float x) {
    if (!(x > 0.0f)) return 0.0f;
    float c = 16.0f * nc_fast_tanhf(x * 0.0625f);
    return c > 0.0f ? c * c : 0.0f;
}

__device__ __forceinline__ void nc_i8_ldsm_x4(
    unsigned &r0, unsigned &r1, unsigned &r2, unsigned &r3, const int8_t *p)
{
    unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}

__device__ __forceinline__ void nc_i8_mma32(
    int *c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1)
{
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t nc_e2m1_s8_reg(uint32_t c) {
    const uint64_t lut_lo = 0x0C08060403020100ULL;
    const uint64_t lut_hi = 0xF4F8FAFCFDFEFF00ULL;
    uint64_t w = (c & 8u) ? lut_hi : lut_lo;
    return (uint32_t)((w >> ((c & 7u) * 8u)) & 0xFFu);
}

// 1 warp per 32-element block, 0-ULP bit-identical to nc_quantize_q8_rows
extern "C" __global__ void nc_quant_q8_fast(
    const float *x_in,
    nc_q8_block_dev *xq_out,
    int n_cols,
    int n_rows)
{
    int blk_idx = (int)blockIdx.x * (int)(blockDim.x >> 5) + (int)(threadIdx.x >> 5);
    int lane = (int)(threadIdx.x & 31u);
    int total_blocks = n_rows * (n_cols >> 5);
    if (blk_idx >= total_blocks) return;

    float v = x_in[(size_t)blk_idx * 32u + (size_t)lane];
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));

    float d = __fdiv_rn(amax, 127.0f);
    float id = d != 0.0f ? __fdiv_rn(1.0f, d) : 0.0f;
    int8_t q = nc_round_i8_clamped(__fmul_rn(v, id));
    int32_t sq = (int32_t)q;
    for (int off = 16; off > 0; off >>= 1)
        sq += __shfl_xor_sync(0xffffffffu, sq, off);

    uint32_t qb = (uint32_t)(uint8_t)q;
    uint32_t p4 = qb
                | (__shfl_down_sync(0xffffffffu, qb, 1) << 8)
                | (__shfl_down_sync(0xffffffffu, qb, 2) << 16)
                | (__shfl_down_sync(0xffffffffu, qb, 3) << 24);
    if ((lane & 3) == 0)
        ((uint32_t *)(xq_out[blk_idx].qs))[lane >> 2] = p4;
    if (lane == 0) {
        xq_out[blk_idx].d = d;
        xq_out[blk_idx].sum_q = sq;
    }
}

// Coalesced 32-lane __dp4a GEMV for T = 1..7 columns (1 warp = 1 row, 8 Q8_0 blocks/step)
extern "C" __global__ void nc_gemv_q8_0_dp4a(
    const unsigned char *W,
    const nc_q8_block_dev *XQ,
    float *Y,
    int n_in,
    int n_out,
    int T)
{
    int lane = (int)(threadIdx.x & 31u);
    int row = (int)blockIdx.x * (int)(blockDim.x >> 5) + (int)(threadIdx.x >> 5);
    if (row >= n_out || T <= 0) return;

    int n_blocks = n_in >> 5;
    size_t row_bytes = (size_t)n_blocks * 34u;
    const unsigned char *wrow = W + (size_t)row * row_bytes;
    int nc = T < 8 ? T : 8;
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    int pair_id = lane >> 3; // 0..3
    int sub = lane & 7;      // 0..7
    int s = sub & 3;         // 0..3

    if ((n_blocks & 1) == 0) {
        for (int b = 0; b < n_blocks; b += 8) {
            int pb = b + pair_id * 2;
            if (pb < n_blocks) {
                const uint32_t *p32 = (const uint32_t *)(wrow + (size_t)pb * 34u);
                float wd;
                uint32_t q4_a, q4_b;
                if (sub < 4) {
                    wd = nc_f16_hw((uint16_t)(p32[0] & 0xFFFFu));
                    q4_a = __funnelshift_r(p32[s],     p32[s + 1], 16);
                    q4_b = __funnelshift_r(p32[4 + s], p32[5 + s], 16);
                } else {
                    wd = nc_f16_hw((uint16_t)(p32[8] >> 16));
                    q4_a = p32[9 + s];
                    q4_b = p32[13 + s];
                }
                int blk_idx = pb + (sub >> 2);
                #pragma unroll
                for (int c = 0; c < 8; c++) {
                    if (c < nc) {
                        const nc_q8_block_dev *xb = XQ + (size_t)c * (size_t)n_blocks + (size_t)blk_idx;
                        const int32_t *x32 = (const int32_t *)(xb->qs);
                        int32_t dot = __dp4a((int32_t)q4_a, x32[s], 0);
                        dot = __dp4a((int32_t)q4_b, x32[4 + s], dot);
                        acc[c] += (float)dot * (wd * xb->d);
                    }
                }
            }
        }
    } else {
        for (int b = (lane >> 2); b < n_blocks; b += 8) {
            const unsigned char *blk = wrow + (size_t)b * 34u;
            uint16_t dh = (uint16_t)blk[0] | ((uint16_t)blk[1] << 8);
            float wd = nc_f16_hw(dh);
            const unsigned char *qp = blk + 2;
            uint32_t q4_a = (uint32_t)qp[4*s+0] | ((uint32_t)qp[4*s+1]<<8) | ((uint32_t)qp[4*s+2]<<16) | ((uint32_t)qp[4*s+3]<<24);
            uint32_t q4_b = (uint32_t)qp[16+4*s+0] | ((uint32_t)qp[16+4*s+1]<<8) | ((uint32_t)qp[16+4*s+2]<<16) | ((uint32_t)qp[16+4*s+3]<<24);
            #pragma unroll
            for (int c = 0; c < 8; c++) {
                if (c < nc) {
                    const nc_q8_block_dev *xb = XQ + (size_t)c * (size_t)n_blocks + (size_t)b;
                    const int32_t *x32 = (const int32_t *)(xb->qs);
                    int32_t dot = __dp4a((int32_t)q4_a, x32[s], 0);
                    dot = __dp4a((int32_t)q4_b, x32[4 + s], dot);
                    acc[c] += (float)dot * (wd * xb->d);
                }
            }
        }
    }

    #pragma unroll
    for (int c = 0; c < 8; c++) {
        if (c < nc) {
            float v = acc[c];
            for (int off = 16; off > 0; off >>= 1)
                v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0)
                Y[(size_t)c * (size_t)n_out + (size_t)row] = v;
        }
    }
}

// Double-buffered sm_120 INT8 Tensor Core GEMM (BM=128, BN=64, BK=64) for Q8_0 x nc_q8_block_dev
extern "C" __global__ void __launch_bounds__(256) nc_gemm_i8_q8_0(
    const unsigned char *W,
    const nc_q8_block_dev *XQ,
    float *Y,
    int n_in,
    int n_out,
    int T)
{
    __shared__ __align__(16) int8_t sA[2][128 * 80];
    __shared__ __align__(16) int8_t sB[2][64 * 80];
    __shared__ float sWs[2][128 * 2];
    __shared__ float sXd[2][64 * 2];

    int tid  = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int wm   = warp >> 1; // 0..3 (32 rows/warp)
    int wn   = warp & 1;  // 0..1 (32 cols/warp)

    int row0 = (int)blockIdx.x * 128;
    int col0 = (int)blockIdx.y * 64;
    int n_blocks = n_in >> 5;
    int nst = n_in >> 6; // BK = 64 = 2 Q8_0 blocks per stage
    size_t row_bytes = (size_t)n_blocks * 34u;

    int ar = tid >> 1; // 0..127
    int ah = tid & 1;  // 0..1
    int gr = row0 + ar;

    auto stage_tile = [&](int st, int buf) {
        int ks_blk = st * 2;
        int8_t *dstA = &sA[buf][ar * 80 + ah * 32];
        if (gr < n_out) {
            const uint32_t *p32 = (const uint32_t *)(W + (size_t)gr * row_bytes + (size_t)ks_blk * 34u);
            if (ah == 0) {
                sWs[buf][ar * 2 + 0] = nc_f16_hw((uint16_t)(p32[0] & 0xFFFFu));
                uint32_t w0 = p32[0], w1 = p32[1], w2 = p32[2], w3 = p32[3], w4 = p32[4];
                uint32_t w5 = p32[5], w6 = p32[6], w7 = p32[7], w8 = p32[8];
                *(uint4 *)(dstA + 0)  = make_uint4(__funnelshift_r(w0, w1, 16), __funnelshift_r(w1, w2, 16),
                                                   __funnelshift_r(w2, w3, 16), __funnelshift_r(w3, w4, 16));
                *(uint4 *)(dstA + 16) = make_uint4(__funnelshift_r(w4, w5, 16), __funnelshift_r(w5, w6, 16),
                                                   __funnelshift_r(w6, w7, 16), __funnelshift_r(w7, w8, 16));
            } else {
                sWs[buf][ar * 2 + 1] = nc_f16_hw((uint16_t)(p32[8] >> 16));
                *(uint4 *)(dstA + 0)  = make_uint4(p32[9],  p32[10], p32[11], p32[12]);
                *(uint4 *)(dstA + 16) = make_uint4(p32[13], p32[14], p32[15], p32[16]);
            }
        } else {
            sWs[buf][ar * 2 + ah] = 0.0f;
            *(uint4 *)(dstA + 0)  = make_uint4(0u, 0u, 0u, 0u);
            *(uint4 *)(dstA + 16) = make_uint4(0u, 0u, 0u, 0u);
        }

        if (tid < 128) {
            int bc = tid >> 1; // 0..63
            int bh = tid & 1;  // 0..1
            int gc = col0 + bc;
            int8_t *dstB = &sB[buf][bc * 80 + bh * 32];
            if (gc < T) {
                const nc_q8_block_dev *xb = XQ + (size_t)gc * (size_t)n_blocks + (size_t)(ks_blk + bh);
                const uint32_t *x32 = (const uint32_t *)(xb->qs);
                sXd[buf][bc * 2 + bh] = xb->d;
                *(uint4 *)(dstB + 0)  = make_uint4(x32[0], x32[1], x32[2], x32[3]);
                *(uint4 *)(dstB + 16) = make_uint4(x32[4], x32[5], x32[6], x32[7]);
            } else {
                sXd[buf][bc * 2 + bh] = 0.0f;
                *(uint4 *)(dstB + 0)  = make_uint4(0u, 0u, 0u, 0u);
                *(uint4 *)(dstB + 16) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    float acc[2][4][4];
    #pragma unroll
    for (int mt = 0; mt < 2; mt++)
        #pragma unroll
        for (int nt = 0; nt < 4; nt++)
            #pragma unroll
            for (int e = 0; e < 4; e++)
                acc[mt][nt][e] = 0.0f;

    stage_tile(0, 0);
    __syncthreads();

    for (int st = 0; st < nst; st++) {
        int cur = st & 1;
        if (st + 1 < nst) stage_tile(st + 1, cur ^ 1);

        #pragma unroll
        for (int kb = 0; kb < 2; kb++) {
            unsigned af[2][4], bf[2][4];
            #pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                nc_i8_ldsm_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                              &sA[cur][(wm * 32 + mt * 16 + (lane & 15)) * 80 + kb * 32 + (lane >> 4) * 16]);
            }
            #pragma unroll
            for (int np = 0; np < 2; np++) {
                nc_i8_ldsm_x4(bf[np][0], bf[np][1], bf[np][2], bf[np][3],
                              &sB[cur][(wn * 32 + np * 16 + (lane & 7) + ((lane >> 4) << 3)) * 80 + kb * 32 + ((lane >> 3) & 1) * 16]);
            }

            float wsr[2][2], xdr[4][2];
            #pragma unroll
            for (int mt = 0; mt < 2; mt++)
                #pragma unroll
                for (int h = 0; h < 2; h++)
                    wsr[mt][h] = sWs[cur][(wm * 32 + mt * 16 + (lane >> 2) + h * 8) * 2 + kb];
            #pragma unroll
            for (int nt = 0; nt < 4; nt++)
                #pragma unroll
                for (int e = 0; e < 2; e++)
                    xdr[nt][e] = sXd[cur][(wn * 32 + nt * 8 + (lane & 3) * 2 + e) * 2 + kb];

            #pragma unroll
            for (int mt = 0; mt < 2; mt++) {
                #pragma unroll
                for (int nt = 0; nt < 4; nt++) {
                    const unsigned *b = &bf[nt >> 1][(nt & 1) * 2];
                    int c[4] = { 0, 0, 0, 0 };
                    nc_i8_mma32(c, af[mt][0], af[mt][1], af[mt][2], af[mt][3], b[0], b[1]);
                    #pragma unroll
                    for (int e = 0; e < 4; e++) {
                        acc[mt][nt][e] += wsr[mt][e >> 1] * xdr[nt][e & 1] * (float)c[e];
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mt = 0; mt < 2; mt++) {
        #pragma unroll
        for (int nt = 0; nt < 4; nt++) {
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int r = row0 + wm * 32 + mt * 16 + (lane >> 2) + (e >> 1) * 8;
                int c = col0 + wn * 32 + nt * 8 + (lane & 3) * 2 + (e & 1);
                if (r < n_out && c < T) {
                    Y[(size_t)c * (size_t)n_out + (size_t)r] = acc[mt][nt][e];
                }
            }
        }
    }
}

// Coalesced 32-lane uint4 BF16 GEMV for T = 1..7 (1 warp = 1 row, 256 elements/step)
extern "C" __global__ void nc_gemv_bf16_fast(
    const uint16_t *W,
    const float *X,
    float *Y,
    int n_in,
    int n_out,
    int T)
{
    int lane = (int)(threadIdx.x & 31u);
    int row = (int)blockIdx.x * (int)(blockDim.x >> 5) + (int)(threadIdx.x >> 5);
    if (row >= n_out || T <= 0) return;

    int nc = T < 8 ? T : 8;
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    const uint16_t *wrow = W + (size_t)row * (size_t)n_in;

    int d = lane * 8;
    for (; d + 8 <= n_in; d += 256) {
        uint4 wv = *(const uint4 *)(wrow + d);
        float wf[8];
        wf[0] = __uint_as_float((wv.x & 0xFFFFu) << 16);
        wf[1] = __uint_as_float(wv.x & 0xFFFF0000u);
        wf[2] = __uint_as_float((wv.y & 0xFFFFu) << 16);
        wf[3] = __uint_as_float(wv.y & 0xFFFF0000u);
        wf[4] = __uint_as_float((wv.z & 0xFFFFu) << 16);
        wf[5] = __uint_as_float(wv.z & 0xFFFF0000u);
        wf[6] = __uint_as_float((wv.w & 0xFFFFu) << 16);
        wf[7] = __uint_as_float(wv.w & 0xFFFF0000u);
        #pragma unroll
        for (int c = 0; c < 8; c++) {
            if (c < nc) {
                const float *xc = X + (size_t)c * (size_t)n_in + d;
                float4 x0 = *(const float4 *)(xc + 0);
                float4 x1 = *(const float4 *)(xc + 4);
                float s = wf[0] * x0.x + wf[1] * x0.y + wf[2] * x0.z + wf[3] * x0.w
                        + wf[4] * x1.x + wf[5] * x1.y + wf[6] * x1.z + wf[7] * x1.w;
                acc[c] += s;
            }
        }
    }

    #pragma unroll
    for (int c = 0; c < 8; c++) {
        if (c < nc) {
            float v = acc[c];
            for (int off = 16; off > 0; off >>= 1)
                v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0)
                Y[(size_t)c * (size_t)n_out + (size_t)row] = v;
        }
    }
}

// Coalesced shared-X 32-column FP32 BF16 GEMM (4 warps = 4 rows x 32 cols per CTA, exact FP32 router X!)
extern "C" __global__ void __launch_bounds__(128) nc_gemm_bf16_fast(
    const uint16_t *W,
    const float *X,
    float *Y,
    int n_in,
    int n_out,
    int T)
{
    __shared__ __align__(16) float sX[32][260];
    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int row = (int)blockIdx.x * 4 + warp;
    int col0 = (int)blockIdx.y * 32;
    int nc = (T - col0) < 32 ? (T - col0) : 32;
    if (nc <= 0) return;

    float acc[32];
    #pragma unroll
    for (int c = 0; c < 32; c++) acc[c] = 0.0f;

    const uint16_t *wrow = (row < n_out) ? (W + (size_t)row * (size_t)n_in) : NULL;

    for (int k0 = 0; k0 < n_in; k0 += 256) {
        // 128 threads load [32, 256] = 8192 floats = 2048 float4s -> 16 float4s/thread
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            int idx = tid + i * 128; // 0..2047
            int c = idx >> 6;        // 0..31
            int f4 = (idx & 63) * 4; // 0..252
            float4 v = (c < nc && (k0 + f4) < n_in)
                     ? *(const float4 *)(X + (size_t)(col0 + c) * (size_t)n_in + (size_t)(k0 + f4))
                     : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            *(float4 *)(&sX[c][f4]) = v;
        }
        __syncthreads();

        if (wrow && (k0 + lane * 8) < n_in) {
            uint4 wv = *(const uint4 *)(wrow + k0 + lane * 8);
            float wf0 = __uint_as_float((wv.x & 0xFFFFu) << 16);
            float wf1 = __uint_as_float(wv.x & 0xFFFF0000u);
            float wf2 = __uint_as_float((wv.y & 0xFFFFu) << 16);
            float wf3 = __uint_as_float(wv.y & 0xFFFF0000u);
            float wf4 = __uint_as_float((wv.z & 0xFFFFu) << 16);
            float wf5 = __uint_as_float(wv.z & 0xFFFF0000u);
            float wf6 = __uint_as_float((wv.w & 0xFFFFu) << 16);
            float wf7 = __uint_as_float(wv.w & 0xFFFF0000u);
            int xoff = lane * 8;
            float4 x0, x1;
            #pragma unroll
            for (int c = 0; c < 32; c++) {
                if (c < nc) {
                    x0 = *(const float4 *)(&sX[c][xoff + 0]);
                    x1 = *(const float4 *)(&sX[c][xoff + 4]);
                    acc[c] += wf0 * x0.x + wf1 * x0.y + wf2 * x0.z + wf3 * x0.w
                            + wf4 * x1.x + wf5 * x1.y + wf6 * x1.z + wf7 * x1.w;
                }
            }
        }
        __syncthreads();
    }

    if (row < n_out) {
        #pragma unroll
        for (int c = 0; c < 32; c++) {
            if (c < nc) {
                float v = acc[c];
                for (int off = 16; off > 0; off >>= 1)
                    v += __shfl_down_sync(0xffffffffu, v, off);
                if (lane == 0)
                    Y[(size_t)(col0 + c) * (size_t)n_out + (size_t)row] = v;
            }
        }
    }
}

extern "C" __global__ void nc_hc_read_rmsnorm_fast(
    const float *H,
    const uint16_t *hc_read_bf16,
    const uint16_t *norm_bf16,
    float *x_out,
    float eps,
    int D,
    int T)
{
    __shared__ float sm_w[8];
    __shared__ float sm_inv;
    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    if (t >= T) return;

    float r0 = nc_bf16_to_f32(hc_read_bf16[0]);
    float r1 = nc_bf16_to_f32(hc_read_bf16[1]);
    float r2 = nc_bf16_to_f32(hc_read_bf16[2]);
    const float *H0 = H + (size_t)t * 3u * (size_t)D;
    const float *H1 = H0 + D;
    const float *H2 = H1 + D;

    float ss = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float u = r0 * H0[d] + r1 * H1[d] + r2 * H2[d];
        ss += u * u;
    }
    for (int off = 16; off > 0; off >>= 1)
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (lane == 0) sm_w[warp] = ss;
    __syncthreads();

    if (warp == 0) {
        float v = (lane < 8) ? sm_w[lane] : 0.0f;
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (lane == 0) sm_inv = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();

    float inv = sm_inv;
    float *xo = x_out + (size_t)t * (size_t)D;
    for (int d = tid; d < D; d += 256) {
        float u = r0 * H0[d] + r1 * H1[d] + r2 * H2[d];
        xo[d] = (u * inv) * nc_bf16_to_f32(norm_bf16[d]);
    }
}

extern "C" __global__ void nc_rmsnorm_rows_fast(
    const float *x_in,
    const uint16_t *norm_bf16,
    float *x_out,
    float eps,
    int C,
    int T)
{
    __shared__ float sm_w[8];
    __shared__ float sm_inv;
    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    if (t >= T) return;

    const float *xi = x_in + (size_t)t * (size_t)C;
    float ss = 0.0f;
    for (int c = tid; c < C; c += 256) {
        float v = xi[c];
        ss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1)
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    if (lane == 0) sm_w[warp] = ss;
    __syncthreads();

    if (warp == 0) {
        float v = (lane < 8) ? sm_w[lane] : 0.0f;
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (lane == 0) sm_inv = rsqrtf(v / (float)C + eps);
    }
    __syncthreads();

    float inv = sm_inv;
    float *xo = x_out + (size_t)t * (size_t)C;
    for (int c = tid; c < C; c += 256) {
        xo[c] = (xi[c] * inv) * nc_bf16_to_f32(norm_bf16[c]);
    }
}

extern "C" __global__ void nc_layernorm_rows_fast(
    const float *x_in,
    const uint16_t *w_bf16,
    const uint16_t *b_bf16,
    float *x_out,
    float eps,
    int C,
    int T)
{
    __shared__ float sm_w1[8], sm_w2[8];
    __shared__ float sm_mean, sm_inv;
    int t = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    if (t >= T) return;

    const float *xi = x_in + (size_t)t * (size_t)C;
    float s1 = 0.0f;
    for (int c = tid; c < C; c += 256) s1 += xi[c];
    for (int off = 16; off > 0; off >>= 1) s1 += __shfl_xor_sync(0xffffffffu, s1, off);
    if (lane == 0) sm_w1[warp] = s1;
    __syncthreads();

    if (warp == 0) {
        float v = (lane < 8) ? sm_w1[lane] : 0.0f;
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (lane == 0) sm_mean = v / (float)C;
    }
    __syncthreads();

    float mean = sm_mean;
    float s2 = 0.0f;
    for (int c = tid; c < C; c += 256) {
        float df = xi[c] - mean;
        s2 += df * df;
    }
    for (int off = 16; off > 0; off >>= 1) s2 += __shfl_xor_sync(0xffffffffu, s2, off);
    if (lane == 0) sm_w2[warp] = s2;
    __syncthreads();

    if (warp == 0) {
        float v = (lane < 8) ? sm_w2[lane] : 0.0f;
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        if (lane == 0) sm_inv = rsqrtf(v / (float)C + eps);
    }
    __syncthreads();

    float inv = sm_inv;
    float *xo = x_out + (size_t)t * (size_t)C;
    for (int c = tid; c < C; c += 256) {
        xo[c] = (xi[c] - mean) * inv * nc_bf16_to_f32(w_bf16[c]) + nc_bf16_to_f32(b_bf16[c]);
    }
}

extern "C" __global__ void nc_clamped_relu2_fast(const float *x_in, float *y_out, int n) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) y_out[i] = nc_fast_crelu2(x_in[i]);
}

extern "C" __global__ void nc_gdp_conv_silu_fast(
    const float *q_raw,
    const float *k_raw,
    const float *v_raw,
    const uint16_t *conv_w_bf16,
    unsigned char *conv_ring_base,
    uint64_t slot_stride_bytes,
    int slot_in,
    int verify_ring,
    float *conv_out,
    int qdim,
    int kdim,
    int vdim,
    int T,
    int reset_state)
{
    int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int cdim = qdim + kdim + vdim;
    if (c >= cdim) return;

    const uint16_t *kw = conv_w_bf16 + (size_t)c * 4u;
    float w0 = nc_bf16_to_f32(kw[0]);
    float w1 = nc_bf16_to_f32(kw[1]);
    float w2 = nc_bf16_to_f32(kw[2]);
    float w3 = nc_bf16_to_f32(kw[3]);

    float *conv_in = (float *)(conv_ring_base + (uint64_t)slot_in * slot_stride_bytes);
    float h0 = reset_state ? 0.0f : conv_in[c];
    float h1 = reset_state ? 0.0f : conv_in[cdim + c];
    float h2 = reset_state ? 0.0f : conv_in[2 * cdim + c];

    int src_kind = (c < qdim) ? 0 : (c < qdim + kdim ? 1 : 2);
    const float *src_base = (src_kind == 0) ? (q_raw + c)
                          : (src_kind == 1) ? (k_raw + (c - qdim))
                                            : (v_raw + (c - qdim - kdim));
    size_t src_stride = (src_kind == 0) ? (size_t)qdim : (src_kind == 1 ? (size_t)kdim : (size_t)vdim);

    for (int t = 0; t < T; t++) {
        float zt = src_base[(size_t)t * src_stride];
        float acc = (w0 * h0 + w1 * h1) + (w2 * h2 + w3 * zt);
        conv_out[(size_t)t * (size_t)cdim + (size_t)c] = nc_fast_silu(acc);
        h0 = h1;
        h1 = h2;
        h2 = zt;
        if (verify_ring) {
            int dst_slot = (slot_in + 1 + t) % 5;
            float *conv_dst = (float *)(conv_ring_base + (uint64_t)dst_slot * slot_stride_bytes);
            conv_dst[c]            = h0;
            conv_dst[cdim + c]     = h1;
            conv_dst[2 * cdim + c] = h2;
        }
    }

    if (!verify_ring) {
        conv_in[c]            = h0;
        conv_in[cdim + c]     = h1;
        conv_in[2 * cdim + c] = h2;
    }
}

extern "C" __global__ void nc_gdp_prep_qkv_gates_fast(
    const float *conv_out,
    const float *alpha_raw,
    const float *beta_raw,
    const float *ssm_a,
    const uint16_t *ssm_dt_bf16,
    float *q_out,
    float *k_out,
    float *v_out,
    float *decay_out,
    float *beta_out,
    int H,
    int K_qk,
    int V_dim,
    int T)
{
    int h = (int)blockIdx.x;
    int t = (int)blockIdx.y;
    int l = (int)threadIdx.x;
    if (h >= H || t >= T) return;

    int qdim = H * K_qk;
    int kdim = 3 * qdim;
    int vdim = 3 * H * V_dim;
    int cdim = qdim + kdim + vdim;
    const float *crow = conv_out + (size_t)t * (size_t)cdim;

    const float *qsrc = crow + h * K_qk;
    float *qdst = q_out + ((size_t)t * (size_t)H + (size_t)h) * (size_t)K_qk;
    float qss = 0.0f;
    for (int p = l; p < K_qk; p += 32) {
        float v = qsrc[p];
        qss += v * v;
    }
    for (int off = 16; off > 0; off >>= 1)
        qss += __shfl_xor_sync(0xffffffffu, qss, off);
    float q_scale = rsqrtf(qss + 1e-6f) * rsqrtf((float)K_qk);
    for (int p = l; p < K_qk; p += 32)
        qdst[p] = qsrc[p] * q_scale;

    for (int u = 0; u < 3; u++) {
        const float *ksrc = crow + qdim + (u * H + h) * K_qk;
        float *kdst = k_out + (((size_t)t * 3u + (size_t)u) * (size_t)H + (size_t)h) * (size_t)K_qk;
        float kss = 0.0f;
        for (int p = l; p < K_qk; p += 32) {
            float v = ksrc[p];
            kss += v * v;
        }
        for (int off = 16; off > 0; off >>= 1)
            kss += __shfl_xor_sync(0xffffffffu, kss, off);
        float k_scale = rsqrtf(kss + 1e-6f);
        for (int p = l; p < K_qk; p += 32)
            kdst[p] = ksrc[p] * k_scale;
    }

    for (int u = 0; u < 3; u++) {
        const float *vsrc = crow + qdim + kdim + (u * H + h) * V_dim;
        float *vdst = v_out + (((size_t)t * 3u + (size_t)u) * (size_t)H + (size_t)h) * (size_t)V_dim;
        for (int p = l; p < V_dim; p += 32)
            vdst[p] = vsrc[p];
    }

    if (l == 0) {
        float al = alpha_raw[(size_t)t * (size_t)H + (size_t)h];
        float dt = nc_bf16_to_f32(ssm_dt_bf16[h]);
        float g  = ssm_a[h] * nc_fast_softplus(al + dt);
        decay_out[(size_t)t * (size_t)H + (size_t)h] = nc_fast_expf(g);
        for (int u = 0; u < 3; u++) {
            float bl = beta_raw[(size_t)t * 3u * (size_t)H + (size_t)(u * H + h)];
            beta_out[((size_t)t * 3u + (size_t)u) * (size_t)H + (size_t)h] = nc_fast_sigmoid(bl);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) nc_gdp_recur_fast(
    const float *q,
    const float *k,
    const float *v,
    const float *decay,
    const float *beta,
    const float *gate_raw,
    const uint16_t *ssm_norm_bf16,
    unsigned char *S_ring_base,
    uint64_t slot_stride_bytes,
    int slot_in,
    int verify_ring,
    float *gdp_out,
    float rms_eps,
    int H,
    int K_qk,
    int V_dim,
    int T,
    int reset_state)
{
    __shared__ float sm_oz[64];

    int h = (int)blockIdx.x;
    int l = (int)threadIdx.x; // 0..31
    int w = (int)threadIdx.y; // 0..7
    if (h >= H) return;

    int ck = K_qk >> 5;
    size_t head_off = (size_t)h * (size_t)V_dim * (size_t)K_qk;
    float *Sh_in = (float *)(S_ring_base + (uint64_t)slot_in * slot_stride_bytes) + head_off;

    float nw0 = 0.0f, nw1 = 0.0f;
    if (w == 0) {
        const uint16_t *nw = ssm_norm_bf16 + h * V_dim;
        if (l < V_dim) nw0 = nc_bf16_to_f32(nw[l]);
        if (l + 32 < V_dim) nw1 = nc_bf16_to_f32(nw[l + 32]);
    }

    float s[8][4];
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        int uv = w * 8 + r;
        #pragma unroll
        for (int c = 0; c < 4; c++) {
            int col = c * 32 + l;
            s[r][c] = (!reset_state && uv < V_dim && c < ck) ? Sh_in[uv * K_qk + col] : 0.0f;
        }
    }

    if (ck == 4 && V_dim == 64) {
        // Fast unrolled path for exact Nano geometry (K_qk = 128, V_dim = 64)
        for (int t = 0; t < T; t++) {
            float dec = decay[(size_t)t * (size_t)H + (size_t)h];
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                s[r][0] *= dec; s[r][1] *= dec; s[r][2] *= dec; s[r][3] *= dec;
            }

            #pragma unroll
            for (int u = 0; u < 3; u++) {
                const float *ku = k + (((size_t)t * 3u + (size_t)u) * (size_t)H + (size_t)h) * 128u;
                const float *vu = v + (((size_t)t * 3u + (size_t)u) * (size_t)H + (size_t)h) * 64u;
                float bet = beta[((size_t)t * 3u + (size_t)u) * (size_t)H + (size_t)h];
                float k0 = ku[l], k1 = ku[32 + l], k2 = ku[64 + l], k3 = ku[96 + l];

                float p[8];
                #pragma unroll
                for (int r = 0; r < 8; r++)
                    p[r] = s[r][0] * k0 + s[r][1] * k1 + s[r][2] * k2 + s[r][3] * k3;

                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    #pragma unroll
                    for (int r = 0; r < 8; r++)
                        p[r] += __shfl_xor_sync(0xffffffffu, p[r], off);
                }

                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    float err = (vu[w * 8 + r] - p[r]) * bet;
                    s[r][0] += err * k0; s[r][1] += err * k1;
                    s[r][2] += err * k2; s[r][3] += err * k3;
                }
            }

            const float *qh = q + ((size_t)t * (size_t)H + (size_t)h) * 128u;
            const float *gh = gate_raw + ((size_t)t * (size_t)H + (size_t)h) * 64u;
            float q0 = qh[l], q1 = qh[32 + l], q2 = qh[64 + l], q3 = qh[96 + l];

            float op[8];
            #pragma unroll
            for (int r = 0; r < 8; r++)
                op[r] = s[r][0] * q0 + s[r][1] * q1 + s[r][2] * q2 + s[r][3] * q3;

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                #pragma unroll
                for (int r = 0; r < 8; r++)
                    op[r] += __shfl_down_sync(0xffffffffu, op[r], off);
            }
            if (l == 0) {
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    int uv = w * 8 + r;
                    sm_oz[uv] = op[r] * nc_fast_silu(gh[uv]);
                }
            }
            __syncthreads();

            if (w == 0) {
                float v0 = sm_oz[l];
                float v1 = sm_oz[l + 32];
                float ss = v0 * v0 + v1 * v1;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    ss += __shfl_xor_sync(0xffffffffu, ss, off);
                float inv = rsqrtf(ss * (1.0f / 64.0f) + rms_eps);
                float *odst = gdp_out + ((size_t)t * (size_t)H + (size_t)h) * 64u;
                odst[l]      = (v0 * inv) * nw0;
                odst[l + 32] = (v1 * inv) * nw1;
            }

            if (verify_ring) {
                int dst_slot = (slot_in + 1 + t) % 5;
                float *Sh_dst = (float *)(S_ring_base + (uint64_t)dst_slot * slot_stride_bytes) + head_off;
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    int uv = w * 8 + r;
                    Sh_dst[uv * 128 + l]      = s[r][0];
                    Sh_dst[uv * 128 + 32 + l] = s[r][1];
                    Sh_dst[uv * 128 + 64 + l] = s[r][2];
                    Sh_dst[uv * 128 + 96 + l] = s[r][3];
                }
            }
            __syncthreads();
        }
    } else {
        for (int t = 0; t < T; t++) {
            float dec = decay[(size_t)t * (size_t)H + (size_t)h];
            #pragma unroll
            for (int r = 0; r < 8; r++)
                #pragma unroll
                for (int c = 0; c < 4; c++) s[r][c] *= dec;

            for (int u = 0; u < 3; u++) {
                const float *ku = k + (((size_t)t * 3u + (size_t)u) * (size_t)H + (size_t)h) * (size_t)K_qk;
                const float *vu = v + (((size_t)t * 3u + (size_t)u) * (size_t)H + (size_t)h) * (size_t)V_dim;
                float bet = beta[((size_t)t * 3u + (size_t)u) * (size_t)H + (size_t)h];
                float kj[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                #pragma unroll
                for (int c = 0; c < 4; c++) if (c < ck) kj[c] = ku[c * 32 + l];
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    int uv = w * 8 + r;
                    if (uv < V_dim) {
                        float p = s[r][0] * kj[0] + s[r][1] * kj[1] + s[r][2] * kj[2] + s[r][3] * kj[3];
                        for (int off = 16; off > 0; off >>= 1)
                            p += __shfl_xor_sync(0xffffffffu, p, off);
                        float err = (vu[uv] - p) * bet;
                        #pragma unroll
                        for (int c = 0; c < 4; c++) if (c < ck) s[r][c] += err * kj[c];
                    }
                }
            }

            const float *qh = q + ((size_t)t * (size_t)H + (size_t)h) * (size_t)K_qk;
            const float *gh = gate_raw + ((size_t)t * (size_t)H + (size_t)h) * (size_t)V_dim;
            float qj[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
            #pragma unroll
            for (int c = 0; c < 4; c++) if (c < ck) qj[c] = qh[c * 32 + l];
            #pragma unroll
            for (int r = 0; r < 8; r++) {
                int uv = w * 8 + r;
                if (uv < V_dim) {
                    float op = s[r][0] * qj[0] + s[r][1] * qj[1] + s[r][2] * qj[2] + s[r][3] * qj[3];
                    for (int off = 16; off > 0; off >>= 1)
                        op += __shfl_down_sync(0xffffffffu, op, off);
                    if (l == 0) sm_oz[uv] = op * nc_fast_silu(gh[uv]);
                }
            }
            __syncthreads();

            if (w == 0) {
                float v0 = (l < V_dim) ? sm_oz[l] : 0.0f;
                float v1 = (l + 32 < V_dim) ? sm_oz[l + 32] : 0.0f;
                float ss = v0 * v0 + v1 * v1;
                for (int off = 16; off > 0; off >>= 1)
                    ss += __shfl_xor_sync(0xffffffffu, ss, off);
                float inv = rsqrtf(ss / (float)V_dim + rms_eps);
                float *odst = gdp_out + ((size_t)t * (size_t)H + (size_t)h) * (size_t)V_dim;
                if (l < V_dim) odst[l] = (v0 * inv) * nw0;
                if (l + 32 < V_dim) odst[l + 32] = (v1 * inv) * nw1;
            }
            if (verify_ring) {
                int dst_slot = (slot_in + 1 + t) % 5;
                float *Sh_dst = (float *)(S_ring_base + (uint64_t)dst_slot * slot_stride_bytes) + head_off;
                #pragma unroll
                for (int r = 0; r < 8; r++) {
                    int uv = w * 8 + r;
                    if (uv < V_dim) {
                        #pragma unroll
                        for (int c = 0; c < 4; c++) if (c < ck) Sh_dst[uv * K_qk + c * 32 + l] = s[r][c];
                    }
                }
            }
            __syncthreads();
        }
    }

    if (!verify_ring) {
        #pragma unroll
        for (int r = 0; r < 8; r++) {
            int uv = w * 8 + r;
            if (uv < V_dim) {
                #pragma unroll
                for (int c = 0; c < 4; c++) {
                    if (c < ck) Sh_in[uv * K_qk + c * 32 + l] = s[r][c];
                }
            }
        }
    }
}

// Parallel 256-thread warp-reduced top-K router + parallel warp Q8 quantizer
extern "C" __global__ void nc_moe_route_fast(
    const float *gate_logits,
    const float *exp_probs_b,
    const uint16_t *perm_layer,
    const float *z_in,
    uint16_t *slots_out,
    float *weights_out,
    nc_q8_block_dev *zq_out,
    float routed_scale,
    int E,
    int K_used,
    int moe_latent,
    int T)
{
    __shared__ float    sm_score[512];
    __shared__ uint64_t sm_wbest[8];
    __shared__ int      sm_win[32];
    __shared__ float    sm_rw[32];
    __shared__ int      sm_cur_win;

    int t    = (int)blockIdx.x;
    int tid  = (int)threadIdx.x; // 0..255
    int warp = tid >> 5;
    int lane = tid & 31;
    if (t >= T) return;

    const float *gl = gate_logits + (size_t)t * (size_t)E;
    float sc0 = -1e38f, sc1 = -1e38f;
    float sel0 = -1e38f, sel1 = -1e38f;
    if (tid < E) {
        sc0 = nc_fast_sigmoid(gl[tid]);
        sm_score[tid] = sc0;
        sel0 = sc0 + (exp_probs_b ? exp_probs_b[tid] : 0.0f);
    }
    if (tid + 256 < E) {
        sc1 = nc_fast_sigmoid(gl[tid + 256]);
        sm_score[tid + 256] = sc1;
        sel1 = sc1 + (exp_probs_b ? exp_probs_b[tid + 256] : 0.0f);
    }

    uint64_t k0 = (tid < E)
                ? (((uint64_t)nc_float_to_ord_u32(sel0) << 32) | (uint64_t)(0xFFFFu - (uint32_t)tid))
                : 0ULL;
    uint64_t k1 = (tid + 256 < E)
                ? (((uint64_t)nc_float_to_ord_u32(sel1) << 32) | (uint64_t)(0xFFFFu - (uint32_t)(tid + 256)))
                : 0ULL;

    for (int k = 0; k < K_used; k++) {
        uint64_t my_best = (k0 >= k1) ? k0 : k1;
        for (int off = 16; off > 0; off >>= 1) {
            uint64_t oth = __shfl_xor_sync(0xffffffffu, my_best, off);
            if (oth > my_best) my_best = oth;
        }
        if (lane == 0) sm_wbest[warp] = my_best;
        __syncthreads();

        if (warp == 0) {
            uint64_t wb = (lane < 8) ? sm_wbest[lane] : 0ULL;
            for (int off = 4; off > 0; off >>= 1) {
                uint64_t oth = __shfl_xor_sync(0xffffffffu, wb, off);
                if (oth > wb) wb = oth;
            }
            if (lane == 0) {
                int win_e = (int)(0xFFFFu - (uint32_t)(wb & 0xFFFFu));
                sm_win[k] = win_e;
                sm_cur_win = win_e;
            }
        }
        __syncthreads();

        int we = sm_cur_win;
        if (we == tid) k0 = 0ULL;
        if (we == tid + 256) k1 = 0ULL;
    }

    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < K_used; k++) {
            float uw = sm_score[sm_win[k]];
            sm_rw[k] = uw;
            wsum += uw;
        }
        float inv_w = wsum > 0.0f ? (routed_scale / wsum) : 0.0f;
        for (int k = 0; k < K_used; k++) {
            slots_out[(size_t)t * (size_t)K_used + (size_t)k]   = perm_layer[sm_win[k]];
            weights_out[(size_t)t * (size_t)K_used + (size_t)k] = sm_rw[k] * inv_w;
        }
    }

    // 8 warps quantize z_in[t] across 32-element blocks in parallel
    int n_blocks = moe_latent >> 5;
    const float *zt = z_in + (size_t)t * (size_t)moe_latent;
    nc_q8_block_dev *zqt = zq_out + (size_t)t * (size_t)n_blocks;
    for (int b = warp; b < n_blocks; b += 8) {
        float v = zt[b * 32 + lane];
        float amax = fabsf(v);
        for (int off = 16; off > 0; off >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        float d = __fdiv_rn(amax, 127.0f);
        float id = d != 0.0f ? __fdiv_rn(1.0f, d) : 0.0f;
        int8_t q = nc_round_i8_clamped(__fmul_rn(v, id));
        int32_t sq = (int32_t)q;
        for (int off = 16; off > 0; off >>= 1)
            sq += __shfl_xor_sync(0xffffffffu, sq, off);
        uint32_t qb = (uint32_t)(uint8_t)q;
        uint32_t p4 = qb
                    | (__shfl_down_sync(0xffffffffu, qb, 1) << 8)
                    | (__shfl_down_sync(0xffffffffu, qb, 2) << 16)
                    | (__shfl_down_sync(0xffffffffu, qb, 3) << 24);
        if ((lane & 3) == 0)
            ((uint32_t *)(zqt[b].qs))[lane >> 2] = p4;
        if (lane == 0) {
            zqt[b].d = d;
            zqt[b].sum_q = sq;
        }
    }
}

extern "C" __global__ void nc_mqa_sparse_attn_fast(
    const float *q_in,
    const unsigned char *k_fp8_cache,
    const unsigned char *v_fp8_cache,
    const float *kv_scales_cache,
    const int32_t *sel_keys,
    float *attn_out,
    int n_head,
    int head_dim,
    int idx_topk,
    int pos,
    int T)
{
    extern __shared__ float sm_scores[];
    __shared__ float sm_wmax[8];
    __shared__ float sm_wsum[8];
    __shared__ float sm_gmax;
    __shared__ float sm_inv_sum;

    int h    = (int)blockIdx.x;
    int t    = (int)blockIdx.y;
    int tid  = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    if (h >= n_head || t >= T) return;

    int seq_len    = pos + t + 1;
    bool is_sparse = (seq_len > idx_topk);
    int n_keys     = is_sparse ? idx_topk : seq_len;
    int gw         = head_dim < 128 ? head_dim : 128;
    float scale    = rsqrtf((float)head_dim);

    const float *qh = q_in + ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)head_dim;
    const int32_t *tkeys = sel_keys + (size_t)t * (size_t)idx_topk;

    float local_max = -1e38f;
    for (int i = warp; i < n_keys; i += 8) {
        int tau = is_sparse ? tkeys[i] : i;
        const unsigned char *kt = k_fp8_cache + (size_t)tau * (size_t)head_dim;
        float ks0 = kv_scales_cache[(size_t)tau * 4u + 0u];
        float ks1 = kv_scales_cache[(size_t)tau * 4u + 1u];

        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            float kv = nc_e4m3fn_to_f32(kt[d]) * ((d >= gw) ? ks1 : ks0);
            dot += qh[d] * kv;
        }
        for (int off = 16; off > 0; off >>= 1)
            dot += __shfl_down_sync(0xffffffffu, dot, off);
        if (lane == 0) {
            float sc = dot * scale;
            sm_scores[i] = sc;
            if (sc > local_max) local_max = sc;
        }
    }
    if (lane == 0) sm_wmax[warp] = local_max;
    __syncthreads();

    if (warp == 0) {
        float gm = (lane < 8) ? sm_wmax[lane] : -1e38f;
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 4));
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 2));
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 1));
        if (lane == 0) sm_gmax = gm;
    }
    __syncthreads();

    float gm = sm_gmax;
    float psum = 0.0f;
    for (int i = tid; i < n_keys; i += 256) {
        float p = nc_fast_expf(sm_scores[i] - gm);
        sm_scores[i] = p;
        psum += p;
    }
    for (int off = 16; off > 0; off >>= 1)
        psum += __shfl_xor_sync(0xffffffffu, psum, off);
    if (lane == 0) sm_wsum[warp] = psum;
    __syncthreads();

    if (warp == 0) {
        float zs = (lane < 8) ? sm_wsum[lane] : 0.0f;
        zs += __shfl_xor_sync(0xffffffffu, zs, 4);
        zs += __shfl_xor_sync(0xffffffffu, zs, 2);
        zs += __shfl_xor_sync(0xffffffffu, zs, 1);
        if (lane == 0) sm_inv_sum = 1.0f / zs;
    }
    __syncthreads();

    float inv_z = sm_inv_sum;
    float *odst = attn_out + ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)head_dim;
    if (head_dim <= 128) {
        __shared__ float sm_vhalf[128];
        int d = tid & 127;
        int half = tid >> 7;
        float acc = 0.0f;
        if (d < head_dim) {
            int vg = (d >= gw) ? 3 : 2;
            for (int i = half; i < n_keys; i += 2) {
                int tau = is_sparse ? tkeys[i] : i;
                float vs = kv_scales_cache[(size_t)tau * 4u + (size_t)vg];
                float vv = nc_e4m3fn_to_f32(v_fp8_cache[(size_t)tau * (size_t)head_dim + (size_t)d]) * vs;
                acc += sm_scores[i] * vv;
            }
            if (half == 1) sm_vhalf[d] = acc;
        }
        __syncthreads();
        if (half == 0 && d < head_dim) {
            odst[d] = (acc + sm_vhalf[d]) * inv_z;
        }
    } else {
        for (int d = tid; d < head_dim; d += 256) {
            int vg = (d >= gw) ? 3 : 2;
            float acc = 0.0f;
            for (int i = 0; i < n_keys; i++) {
                int tau = is_sparse ? tkeys[i] : i;
                float vs = kv_scales_cache[(size_t)tau * 4u + (size_t)vg];
                float vv = nc_e4m3fn_to_f32(v_fp8_cache[(size_t)tau * (size_t)head_dim + (size_t)d]) * vs;
                acc += sm_scores[i] * vv;
            }
            odst[d] = acc * inv_z;
        }
    }
}

extern "C" __global__ void nc_mxfp4_hot_w1_fast(
    const unsigned char *w1_hot,
    const nc_q8_block_dev *zq,
    const nc_hot_task_dev *tasks,
    float *hot_h_out,
    int moe_latent,
    int n_ff_exp,
    int n_tasks)
{
    int lane8 = (int)(threadIdx.x & 7u);
    int row = (int)blockIdx.x * 32 + (int)(threadIdx.x >> 3);
    int task_id = (int)blockIdx.y;
    if (row >= n_ff_exp || task_id >= n_tasks) return;

    nc_hot_task_dev tk = tasks[task_id];
    int n_blocks = moe_latent >> 5;
    size_t row_bytes = (size_t)n_blocks * 17u;
    size_t slice_bytes = (size_t)n_ff_exp * row_bytes;
    const unsigned char *wrow = w1_hot + (size_t)tk.slot * slice_bytes + (size_t)row * row_bytes;
    const nc_q8_block_dev *xb_row = zq + (size_t)tk.tok_idx * (size_t)n_blocks;

    float acc = 0.0f;
    for (int b = lane8; b < n_blocks; b += 8) {
        const unsigned char *wb = wrow + (size_t)b * 17u;
        int32_t ib = nc_mxfp4_block_dot_i32(wb + 1, &xb_row[b]);
        float sc = __fmul_rn(nc_e8m0_half_to_f32(wb[0]), xb_row[b].d);
        acc = __fadd_rn(acc, __fmul_rn((float)ib, sc));
    }

    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 4, 8));
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 2, 8));
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 1, 8));
    if (lane8 == 0) {
        hot_h_out[(size_t)task_id * (size_t)n_ff_exp + (size_t)row] = nc_clamped_relu2_val(acc);
    }
}

__device__ __forceinline__ void nc_warp0_quant_q8_block(
    const float *sh_h32, nc_q8_block_dev *dst_blk, int lane)
{
    float v = sh_h32[lane];
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));

    float d = __fdiv_rn(amax, 127.0f);
    float id = d != 0.0f ? __fdiv_rn(1.0f, d) : 0.0f;
    int8_t q = nc_round_i8_clamped(__fmul_rn(v, id));
    int32_t sq = (int32_t)q;
    for (int off = 16; off > 0; off >>= 1)
        sq += __shfl_xor_sync(0xffffffffu, sq, off);

    uint32_t qb = (uint32_t)(uint8_t)q;
    uint32_t p4 = qb
                | (__shfl_down_sync(0xffffffffu, qb, 1) << 8)
                | (__shfl_down_sync(0xffffffffu, qb, 2) << 16)
                | (__shfl_down_sync(0xffffffffu, qb, 3) << 24);
    if ((lane & 3) == 0)
        ((uint32_t *)(dst_blk->qs))[lane >> 2] = p4;
    if (lane == 0) {
        dst_blk->d = d;
        dst_blk->sum_q = sq;
    }
}

// Fused 1-CTA W1 + clamped-ReLU^2 + Q8 activation quantizer (0-ULP identical to
// nc_mxfp4_hot_w1_fast + nc_quant_q8_fast when (n_ff_exp & 31) == 0).
extern "C" __global__ void __launch_bounds__(256) nc_mxfp4_hot_w1q8_fast(
    const unsigned char *w1_hot,
    const nc_q8_block_dev *zq,
    const nc_hot_task_dev *tasks,
    nc_q8_block_dev *hot_hq_out,
    int moe_latent,
    int n_ff_exp,
    int n_tasks)
{
    int n_qblks = n_ff_exp >> 5;
    int task_id = (int)blockIdx.y;
    if ((int)blockIdx.x >= n_qblks || task_id >= n_tasks) return;
    __shared__ float sh_h[32];

    int lane8 = (int)(threadIdx.x & 7u);
    int r32   = (int)(threadIdx.x >> 3);
    int row   = (int)blockIdx.x * 32 + r32;

    nc_hot_task_dev tk = tasks[task_id];
    int n_blocks = moe_latent >> 5;
    size_t row_bytes = (size_t)n_blocks * 17u;
    size_t slice_bytes = (size_t)n_ff_exp * row_bytes;
    const unsigned char *wrow = w1_hot + (size_t)tk.slot * slice_bytes + (size_t)row * row_bytes;
    const nc_q8_block_dev *xb_row = zq + (size_t)tk.tok_idx * (size_t)n_blocks;

    float acc = 0.0f;
    for (int b = lane8; b < n_blocks; b += 8) {
        const unsigned char *wb = wrow + (size_t)b * 17u;
        int32_t ib = nc_mxfp4_block_dot_i32(wb + 1, &xb_row[b]);
        float sc = __fmul_rn(nc_e8m0_half_to_f32(wb[0]), xb_row[b].d);
        acc = __fadd_rn(acc, __fmul_rn((float)ib, sc));
    }

    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 4, 8));
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 2, 8));
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 1, 8));
    if (lane8 == 0) sh_h[r32] = nc_clamped_relu2_val(acc);
    __syncthreads();
    if (threadIdx.x < 32u) {
        nc_warp0_quant_q8_block(sh_h, &hot_hq_out[(size_t)task_id * (size_t)n_qblks + (size_t)blockIdx.x],
                                (int)threadIdx.x);
    }
}

// Grouped sm_120 INT8 Tensor Core MXFP4 W1 (BM=64, BN=16, BK=64, 128 threads)
extern "C" __global__ void __launch_bounds__(128) nc_mxfp4_grouped_tc_w1(
    const unsigned char *w1_hot,
    const nc_q8_block_dev *zq,
    const nc_hot_task_dev *tasks,
    const nc_hot_tile_dev *tiles,
    float *hot_h_out,
    int moe_latent,
    int n_ff_exp,
    int n_tiles)
{
    __shared__ __align__(16) int8_t sA[2][64 * 80];
    __shared__ __align__(16) int8_t sB[2][16 * 80];
    __shared__ float sWs[2][64 * 2];
    __shared__ float sXd[2][16 * 2];

    int tile_id = (int)blockIdx.y;
    if (tile_id >= n_tiles) return;
    nc_hot_tile_dev tl = tiles[tile_id];
    if (tl.n_cols <= 0) return;

    int tid  = (int)threadIdx.x; // 0..127
    int warp = tid >> 5;         // 0..3 (16 rows x 16 cols per warp)
    int lane = tid & 31;
    int row0 = (int)blockIdx.x * 64;

    int n_blocks = moe_latent >> 5;
    int nst = moe_latent >> 6;
    size_t row_bytes = (size_t)n_blocks * 17u;
    size_t slice_bytes = (size_t)n_ff_exp * row_bytes;
    const unsigned char *wslice = w1_hot + (size_t)tl.slot * slice_bytes;

    int ar = tid >> 1; // 0..63
    int ah = tid & 1;  // 0..1
    int gr = row0 + ar;

    auto stage_tile = [&](int st, int buf) {
        int ks_blk = st * 2;
        int8_t *dstA = &sA[buf][ar * 80 + ah * 32];
        if (gr < n_ff_exp) {
            const unsigned char *wb = wslice + (size_t)gr * row_bytes + (size_t)(ks_blk + ah) * 17u;
            sWs[buf][ar * 2 + ah] = nc_e8m0_half_to_f32(wb[0]);
            uint32_t slo[4], shi[4];
            #pragma unroll
            for (int g = 0; g < 4; g++) {
                uint32_t b0 = wb[1 + 4 * g + 0];
                uint32_t b1 = wb[1 + 4 * g + 1];
                uint32_t b2 = wb[1 + 4 * g + 2];
                uint32_t b3 = wb[1 + 4 * g + 3];
                slo[g] = nc_e2m1_s8_reg(b0 & 0xFu) | (nc_e2m1_s8_reg(b1 & 0xFu) << 8)
                       | (nc_e2m1_s8_reg(b2 & 0xFu) << 16) | (nc_e2m1_s8_reg(b3 & 0xFu) << 24);
                shi[g] = nc_e2m1_s8_reg(b0 >> 4) | (nc_e2m1_s8_reg(b1 >> 4) << 8)
                       | (nc_e2m1_s8_reg(b2 >> 4) << 16) | (nc_e2m1_s8_reg(b3 >> 4) << 24);
            }
            *(uint4 *)(dstA + 0)  = make_uint4(slo[0], slo[1], slo[2], slo[3]);
            *(uint4 *)(dstA + 16) = make_uint4(shi[0], shi[1], shi[2], shi[3]);
        } else {
            sWs[buf][ar * 2 + ah] = 0.0f;
            *(uint4 *)(dstA + 0)  = make_uint4(0u, 0u, 0u, 0u);
            *(uint4 *)(dstA + 16) = make_uint4(0u, 0u, 0u, 0u);
        }

        if (tid < 32) {
            int bc = tid >> 1; // 0..15
            int bh = tid & 1;  // 0..1
            int8_t *dstB = &sB[buf][bc * 80 + bh * 32];
            if (bc < tl.n_cols) {
                int tok = tasks[tl.task0 + bc].tok_idx;
                const nc_q8_block_dev *xb = zq + (size_t)tok * (size_t)n_blocks + (size_t)(ks_blk + bh);
                const uint32_t *x32 = (const uint32_t *)(xb->qs);
                sXd[buf][bc * 2 + bh] = xb->d;
                *(uint4 *)(dstB + 0)  = make_uint4(x32[0], x32[1], x32[2], x32[3]);
                *(uint4 *)(dstB + 16) = make_uint4(x32[4], x32[5], x32[6], x32[7]);
            } else {
                sXd[buf][bc * 2 + bh] = 0.0f;
                *(uint4 *)(dstB + 0)  = make_uint4(0u, 0u, 0u, 0u);
                *(uint4 *)(dstB + 16) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    float acc[2][4];
    #pragma unroll
    for (int nt = 0; nt < 2; nt++)
        #pragma unroll
        for (int e = 0; e < 4; e++)
            acc[nt][e] = 0.0f;

    stage_tile(0, 0);
    __syncthreads();

    for (int st = 0; st < nst; st++) {
        int cur = st & 1;
        if (st + 1 < nst) stage_tile(st + 1, cur ^ 1);

        #pragma unroll
        for (int kb = 0; kb < 2; kb++) {
            unsigned af[4], bf[4];
            nc_i8_ldsm_x4(af[0], af[1], af[2], af[3],
                          &sA[cur][(warp * 16 + (lane & 15)) * 80 + kb * 32 + (lane >> 4) * 16]);
            nc_i8_ldsm_x4(bf[0], bf[1], bf[2], bf[3],
                          &sB[cur][((lane & 7) + ((lane >> 4) << 3)) * 80 + kb * 32 + ((lane >> 3) & 1) * 16]);

            float ws0 = sWs[cur][(warp * 16 + (lane >> 2) + 0) * 2 + kb];
            float ws1 = sWs[cur][(warp * 16 + (lane >> 2) + 8) * 2 + kb];

            #pragma unroll
            for (int nt = 0; nt < 2; nt++) {
                const unsigned *b = &bf[nt * 2];
                int c[4] = { 0, 0, 0, 0 };
                nc_i8_mma32(c, af[0], af[1], af[2], af[3], b[0], b[1]);
                float xd0 = sXd[cur][(nt * 8 + (lane & 3) * 2 + 0) * 2 + kb];
                float xd1 = sXd[cur][(nt * 8 + (lane & 3) * 2 + 1) * 2 + kb];
                acc[nt][0] += ws0 * xd0 * (float)c[0];
                acc[nt][1] += ws0 * xd1 * (float)c[1];
                acc[nt][2] += ws1 * xd0 * (float)c[2];
                acc[nt][3] += ws1 * xd1 * (float)c[3];
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int nt = 0; nt < 2; nt++) {
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            int r = row0 + warp * 16 + (lane >> 2) + (e >> 1) * 8;
            int c = nt * 8 + (lane & 3) * 2 + (e & 1);
            if (r < n_ff_exp && c < tl.n_cols) {
                hot_h_out[(size_t)(tl.task0 + c) * (size_t)n_ff_exp + (size_t)r] = nc_fast_crelu2(acc[nt][e]);
            }
        }
    }
}

// Grouped sm_120 INT8 Tensor Core MXFP4 W2 (BM=64, BN=16, BK=64, 128 threads)
extern "C" __global__ void __launch_bounds__(128) nc_mxfp4_grouped_tc_w2(
    const unsigned char *w2_hot,
    const nc_q8_block_dev *hot_hq,
    const nc_hot_task_dev *tasks,
    const nc_hot_tile_dev *tiles,
    float *exp_out,
    int n_ff_exp,
    int moe_latent,
    int K_used,
    int n_tiles)
{
    __shared__ __align__(16) int8_t sA[2][64 * 80];
    __shared__ __align__(16) int8_t sB[2][16 * 80];
    __shared__ float sWs[2][64 * 2];
    __shared__ float sXd[2][16 * 2];

    int tile_id = (int)blockIdx.y;
    if (tile_id >= n_tiles) return;
    nc_hot_tile_dev tl = tiles[tile_id];
    if (tl.n_cols <= 0) return;

    int tid  = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int row0 = (int)blockIdx.x * 64;

    int n_blocks = n_ff_exp >> 5;
    int nst = n_ff_exp >> 6;
    size_t row_bytes = (size_t)n_blocks * 17u;
    size_t slice_bytes = (size_t)moe_latent * row_bytes;
    const unsigned char *wslice = w2_hot + (size_t)tl.slot * slice_bytes;

    int ar = tid >> 1;
    int ah = tid & 1;
    int gr = row0 + ar;

    auto stage_tile = [&](int st, int buf) {
        int ks_blk = st * 2;
        int8_t *dstA = &sA[buf][ar * 80 + ah * 32];
        if (gr < moe_latent) {
            const unsigned char *wb = wslice + (size_t)gr * row_bytes + (size_t)(ks_blk + ah) * 17u;
            sWs[buf][ar * 2 + ah] = nc_e8m0_half_to_f32(wb[0]);
            uint32_t slo[4], shi[4];
            #pragma unroll
            for (int g = 0; g < 4; g++) {
                uint32_t b0 = wb[1 + 4 * g + 0];
                uint32_t b1 = wb[1 + 4 * g + 1];
                uint32_t b2 = wb[1 + 4 * g + 2];
                uint32_t b3 = wb[1 + 4 * g + 3];
                slo[g] = nc_e2m1_s8_reg(b0 & 0xFu) | (nc_e2m1_s8_reg(b1 & 0xFu) << 8)
                       | (nc_e2m1_s8_reg(b2 & 0xFu) << 16) | (nc_e2m1_s8_reg(b3 & 0xFu) << 24);
                shi[g] = nc_e2m1_s8_reg(b0 >> 4) | (nc_e2m1_s8_reg(b1 >> 4) << 8)
                       | (nc_e2m1_s8_reg(b2 >> 4) << 16) | (nc_e2m1_s8_reg(b3 >> 4) << 24);
            }
            *(uint4 *)(dstA + 0)  = make_uint4(slo[0], slo[1], slo[2], slo[3]);
            *(uint4 *)(dstA + 16) = make_uint4(shi[0], shi[1], shi[2], shi[3]);
        } else {
            sWs[buf][ar * 2 + ah] = 0.0f;
            *(uint4 *)(dstA + 0)  = make_uint4(0u, 0u, 0u, 0u);
            *(uint4 *)(dstA + 16) = make_uint4(0u, 0u, 0u, 0u);
        }

        if (tid < 32) {
            int bc = tid >> 1;
            int bh = tid & 1;
            int8_t *dstB = &sB[buf][bc * 80 + bh * 32];
            if (bc < tl.n_cols) {
                const nc_q8_block_dev *xb = hot_hq + (size_t)(tl.task0 + bc) * (size_t)n_blocks + (size_t)(ks_blk + bh);
                const uint32_t *x32 = (const uint32_t *)(xb->qs);
                sXd[buf][bc * 2 + bh] = xb->d;
                *(uint4 *)(dstB + 0)  = make_uint4(x32[0], x32[1], x32[2], x32[3]);
                *(uint4 *)(dstB + 16) = make_uint4(x32[4], x32[5], x32[6], x32[7]);
            } else {
                sXd[buf][bc * 2 + bh] = 0.0f;
                *(uint4 *)(dstB + 0)  = make_uint4(0u, 0u, 0u, 0u);
                *(uint4 *)(dstB + 16) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    float acc[2][4];
    #pragma unroll
    for (int nt = 0; nt < 2; nt++)
        #pragma unroll
        for (int e = 0; e < 4; e++)
            acc[nt][e] = 0.0f;

    stage_tile(0, 0);
    __syncthreads();

    for (int st = 0; st < nst; st++) {
        int cur = st & 1;
        if (st + 1 < nst) stage_tile(st + 1, cur ^ 1);

        #pragma unroll
        for (int kb = 0; kb < 2; kb++) {
            unsigned af[4], bf[4];
            nc_i8_ldsm_x4(af[0], af[1], af[2], af[3],
                          &sA[cur][(warp * 16 + (lane & 15)) * 80 + kb * 32 + (lane >> 4) * 16]);
            nc_i8_ldsm_x4(bf[0], bf[1], bf[2], bf[3],
                          &sB[cur][((lane & 7) + ((lane >> 4) << 3)) * 80 + kb * 32 + ((lane >> 3) & 1) * 16]);

            float ws0 = sWs[cur][(warp * 16 + (lane >> 2) + 0) * 2 + kb];
            float ws1 = sWs[cur][(warp * 16 + (lane >> 2) + 8) * 2 + kb];

            #pragma unroll
            for (int nt = 0; nt < 2; nt++) {
                const unsigned *b = &bf[nt * 2];
                int c[4] = { 0, 0, 0, 0 };
                nc_i8_mma32(c, af[0], af[1], af[2], af[3], b[0], b[1]);
                float xd0 = sXd[cur][(nt * 8 + (lane & 3) * 2 + 0) * 2 + kb];
                float xd1 = sXd[cur][(nt * 8 + (lane & 3) * 2 + 1) * 2 + kb];
                acc[nt][0] += ws0 * xd0 * (float)c[0];
                acc[nt][1] += ws0 * xd1 * (float)c[1];
                acc[nt][2] += ws1 * xd0 * (float)c[2];
                acc[nt][3] += ws1 * xd1 * (float)c[3];
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int nt = 0; nt < 2; nt++) {
        #pragma unroll
        for (int e = 0; e < 4; e++) {
            int r = row0 + warp * 16 + (lane >> 2) + (e >> 1) * 8;
            int c = nt * 8 + (lane & 3) * 2 + (e & 1);
            if (r < moe_latent && c < tl.n_cols) {
                nc_hot_task_dev tk = tasks[tl.task0 + c];
                size_t dst_idx = ((size_t)tk.tok_idx * (size_t)K_used + (size_t)tk.pick_k) * (size_t)moe_latent + (size_t)r;
                exp_out[dst_idx] = acc[nt][e];
            }
        }
    }
}

// Scatter compact CPU warm-expert rows into exp_out so GPU hot W2 runs 100% concurrently with CPU warm experts
extern "C" __global__ void nc_scatter_warm_out(
    const float *warm_compact,
    const uint16_t *warm_pick_idx,
    float *exp_out,
    int moe_latent,
    int n_warm_picks)
{
    int wi = (int)blockIdx.y;
    int d  = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (wi >= n_warm_picks || d >= moe_latent) return;
    size_t dst_pick = (size_t)warm_pick_idx[wi];
    exp_out[dst_pick * (size_t)moe_latent + (size_t)d] = warm_compact[(size_t)wi * (size_t)moe_latent + (size_t)d];
}

// Device-side MoE task & 16-col tile builder for all-hot layers (eliminates PCIe sync/dtoh/htod on MTP!)
extern "C" __global__ void nc_moe_tile_dev(
    const uint16_t *slots,
    nc_hot_task_dev *out_tasks,
    nc_hot_tile_dev *out_tiles,
    int E,
    int K_used,
    int T,
    int max_tiles)
{
    __shared__ uint32_t cnt[512];
    __shared__ uint32_t off[512];
    __shared__ uint32_t base_off[512];
    __shared__ uint32_t tile_off[513];

    int tid = (int)threadIdx.x;
    int total_picks = T * K_used;
    if (max_tiles <= 0) {
        for (int i = tid; i < total_picks; i += 256) {
            int t = i / K_used;
            int k = i - t * K_used;
            out_tasks[i] = (nc_hot_task_dev){ t, k, (int32_t)slots[i], 0 };
        }
        return;
    }

    for (int s = tid; s < 512; s += 256) cnt[s] = 0u;
    __syncthreads();

    for (int i = tid; i < total_picks; i += 256) {
        uint32_t sl = (uint32_t)slots[i];
        if (sl < (uint32_t)E) atomicAdd(&cnt[sl], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t sum = 0u, tsum = 0u;
        for (int s = 0; s < E; s++) {
            uint32_t c = cnt[s];
            base_off[s] = sum;
            off[s] = sum;
            tile_off[s] = tsum;
            sum  += c;
            tsum += (c + 15u) >> 4;
        }
        tile_off[E] = tsum;
    }
    __syncthreads();

    int n_tiles = (int)tile_off[E];
    for (int s = tid; s < E; s += 256) {
        int c = (int)cnt[s];
        if (c > 0) {
            int b_off = (int)base_off[s];
            int t_off = (int)tile_off[s];
            for (int c0 = 0, ti = 0; c0 < c; c0 += 16, ti++) {
                if (t_off + ti < max_tiles) {
                    int nc = (c - c0) < 16 ? (c - c0) : 16;
                    out_tiles[t_off + ti] = (nc_hot_tile_dev){ s, b_off + c0, nc, 0 };
                }
            }
        }
    }
    for (int ti = n_tiles + tid; ti < max_tiles; ti += 256) {
        out_tiles[ti] = (nc_hot_tile_dev){ 0, 0, 0, 0 };
    }
    for (int i = tid; i < total_picks; i += 256) {
        int sl = (int)slots[i];
        if ((uint32_t)sl < (uint32_t)E) {
            uint32_t pos = atomicAdd(&off[sl], 1u);
            int t = i / K_used;
            int k = i - t * K_used;
            out_tasks[pos] = (nc_hot_task_dev){ t, k, sl, 0 };
        }
    }
}

__device__ __forceinline__ void nc_q4k_lane8_f32(const unsigned char *blk, int lane, float wf[8]) {
    int ib = lane >> 2;
    int l0 = (lane & 3) * 8;
    float dall = nc_f16_hw(nc_u16_le(blk + 0));
    float dmin = nc_f16_hw(nc_u16_le(blk + 2));
    uint8_t sc, mn;
    nc_get_scale_min_k4(ib, blk + 4, &sc, &mn);
    float d = dall * (float)sc;
    float neg_m = -dmin * (float)mn;
    const unsigned char *qp = blk + 16 + (ib >> 1) * 32 + l0;
    uint32_t w0 = nc_u32_le(qp + 0);
    uint32_t w1 = nc_u32_le(qp + 4);
    int sh = (ib & 1) * 4;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        wf[j + 0] = d * (float)((w0 >> (8 * j + sh)) & 0xFu) + neg_m;
        wf[j + 4] = d * (float)((w1 >> (8 * j + sh)) & 0xFu) + neg_m;
    }
}

__device__ __forceinline__ void nc_q5k_lane8_f32(const unsigned char *blk, int lane, float wf[8]) {
    int ib = lane >> 2;
    int l0 = (lane & 3) * 8;
    float dall = nc_f16_hw(nc_u16_le(blk + 0));
    float dmin = nc_f16_hw(nc_u16_le(blk + 2));
    uint8_t sc, mn;
    nc_get_scale_min_k4(ib, blk + 4, &sc, &mn);
    float d = dall * (float)sc;
    float neg_m = -dmin * (float)mn;
    const unsigned char *qp = blk + 48 + (ib >> 1) * 32 + l0;
    const unsigned char *hp = blk + 16 + l0;
    uint32_t w0 = nc_u32_le(qp + 0), w1 = nc_u32_le(qp + 4);
    uint32_t h0 = nc_u32_le(hp + 0), h1 = nc_u32_le(hp + 4);
    int sh = (ib & 1) * 4;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        uint32_t qlo0 = (w0 >> (8 * j + sh)) & 0xFu;
        uint32_t qhi0 = ((h0 >> (8 * j + ib)) & 1u) << 4;
        uint32_t qlo1 = (w1 >> (8 * j + sh)) & 0xFu;
        uint32_t qhi1 = ((h1 >> (8 * j + ib)) & 1u) << 4;
        wf[j + 0] = d * (float)(qlo0 | qhi0) + neg_m;
        wf[j + 4] = d * (float)(qlo1 | qhi1) + neg_m;
    }
}

__device__ __forceinline__ void nc_q6k_lane8_f32(const unsigned char *blk, int lane, float wf[8]) {
    int ib = lane >> 2;
    int l0 = (lane & 3) * 8;
    float dall = nc_f16_hw(nc_u16_le(blk + 208));
    int half_i = ib >> 2;
    int sub4   = ib & 3;
    float ds = dall * (float)(int)(int8_t)blk[192 + ib * 2 + (l0 >> 4)];
    const unsigned char *qlp = blk + half_i * 64 + ((sub4 & 1) ? 32 : 0) + l0;
    const unsigned char *qhp = blk + 128 + half_i * 32 + l0;
    int lsh = (sub4 >= 2) ? 4 : 0;
    int hsh = 2 * sub4;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        int qlo = (qlp[j] >> lsh) & 0xFu;
        int qhi = (qhp[j] >> hsh) & 3u;
        wf[j] = ds * (float)((qlo | (qhi << 4)) - 32);
    }
}

#define NC_DEF_KQUANT_FAST(SUF, SBB, DEC_FN) \
extern "C" __global__ void nc_gemv_##SUF##_fast( \
    const unsigned char *W, const float *X, float *Y, int n_in, int n_out, int T) \
{ \
    int lane = (int)(threadIdx.x & 31u); \
    int row = (int)blockIdx.x * (int)(blockDim.x >> 5) + (int)(threadIdx.x >> 5); \
    if (row >= n_out || T <= 0) return; \
    int nc = T < 8 ? T : 8; \
    float acc[8] = { 0, 0, 0, 0, 0, 0, 0, 0 }; \
    size_t row_bytes = (size_t)(n_in >> 8) * (size_t)(SBB); \
    const unsigned char *wrow = W + (size_t)row * row_bytes; \
    for (int k0 = 0; k0 < n_in; k0 += 256) { \
        const unsigned char *blk = wrow + (size_t)(k0 >> 8) * (size_t)(SBB); \
        float wf[8]; \
        DEC_FN(blk, lane, wf); \
        int d = k0 + lane * 8; \
        _Pragma("unroll") \
        for (int c = 0; c < 8; c++) { \
            if (c < nc) { \
                const float *xc = X + (size_t)c * (size_t)n_in + d; \
                float4 x0 = *(const float4 *)(xc + 0); \
                float4 x1 = *(const float4 *)(xc + 4); \
                acc[c] += wf[0] * x0.x + wf[1] * x0.y + wf[2] * x0.z + wf[3] * x0.w \
                        + wf[4] * x1.x + wf[5] * x1.y + wf[6] * x1.z + wf[7] * x1.w; \
            } \
        } \
    } \
    _Pragma("unroll") \
    for (int c = 0; c < 8; c++) { \
        if (c < nc) { \
            float v = acc[c]; \
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off); \
            if (lane == 0) Y[(size_t)c * (size_t)n_out + (size_t)row] = v; \
        } \
    } \
} \
extern "C" __global__ void __launch_bounds__(128) nc_gemm_##SUF##_fast( \
    const unsigned char *W, const float *X, float *Y, int n_in, int n_out, int T) \
{ \
    __shared__ __align__(16) float sX[32][260]; \
    int tid = (int)threadIdx.x; \
    int warp = tid >> 5; \
    int lane = tid & 31; \
    int row = (int)blockIdx.x * 4 + warp; \
    int col0 = (int)blockIdx.y * 32; \
    int nc = (T - col0) < 32 ? (T - col0) : 32; \
    if (nc <= 0) return; \
    float acc[32]; \
    _Pragma("unroll") \
    for (int c = 0; c < 32; c++) acc[c] = 0.0f; \
    size_t row_bytes = (size_t)(n_in >> 8) * (size_t)(SBB); \
    const unsigned char *wrow = (row < n_out) ? (W + (size_t)row * row_bytes) : NULL; \
    for (int k0 = 0; k0 < n_in; k0 += 256) { \
        _Pragma("unroll") \
        for (int i = 0; i < 16; i++) { \
            int idx = tid + i * 128; \
            int c = idx >> 6; \
            int f4 = (idx & 63) * 4; \
            float4 v = (c < nc && (k0 + f4) < n_in) \
                     ? *(const float4 *)(X + (size_t)(col0 + c) * (size_t)n_in + (size_t)(k0 + f4)) \
                     : make_float4(0.0f, 0.0f, 0.0f, 0.0f); \
            *(float4 *)(&sX[c][f4]) = v; \
        } \
        __syncthreads(); \
        if (wrow) { \
            float wf[8]; \
            DEC_FN(wrow + (size_t)(k0 >> 8) * (size_t)(SBB), lane, wf); \
            int xoff = lane * 8; \
            _Pragma("unroll") \
            for (int c = 0; c < 32; c++) { \
                if (c < nc) { \
                    float4 x0 = *(const float4 *)(&sX[c][xoff + 0]); \
                    float4 x1 = *(const float4 *)(&sX[c][xoff + 4]); \
                    acc[c] += wf[0] * x0.x + wf[1] * x0.y + wf[2] * x0.z + wf[3] * x0.w \
                            + wf[4] * x1.x + wf[5] * x1.y + wf[6] * x1.z + wf[7] * x1.w; \
                } \
            } \
        } \
        __syncthreads(); \
    } \
    if (row < n_out) { \
        _Pragma("unroll") \
        for (int c = 0; c < 32; c++) { \
            if (c < nc) { \
                float v = acc[c]; \
                for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off); \
                if (lane == 0) Y[(size_t)(col0 + c) * (size_t)n_out + (size_t)row] = v; \
            } \
        } \
    } \
}

NC_DEF_KQUANT_FAST(q4k, 144u, nc_q4k_lane8_f32)
NC_DEF_KQUANT_FAST(q5k, 176u, nc_q5k_lane8_f32)
NC_DEF_KQUANT_FAST(q6k, 210u, nc_q6k_lane8_f32)
#undef NC_DEF_KQUANT_FAST

extern "C" __global__ void nc_mxfp4_hot_w2_fast(
    const unsigned char *w2_hot,
    const nc_q8_block_dev *hot_hq,
    const nc_hot_task_dev *tasks,
    float *exp_out,
    int n_ff_exp,
    int moe_latent,
    int K_used,
    int n_tasks)
{
    int lane8 = (int)(threadIdx.x & 7u);
    int row = (int)blockIdx.x * 32 + (int)(threadIdx.x >> 3);
    int task_id = (int)blockIdx.y;
    if (row >= moe_latent || task_id >= n_tasks) return;

    nc_hot_task_dev tk = tasks[task_id];
    int n_blocks = n_ff_exp >> 5;
    size_t row_bytes = (size_t)n_blocks * 17u;
    size_t slice_bytes = (size_t)moe_latent * row_bytes;
    const unsigned char *wrow = w2_hot + (size_t)tk.slot * slice_bytes + (size_t)row * row_bytes;
    const nc_q8_block_dev *xb_row = hot_hq + (size_t)task_id * (size_t)n_blocks;

    float acc = 0.0f;
    for (int b = lane8; b < n_blocks; b += 8) {
        const unsigned char *wb = wrow + (size_t)b * 17u;
        int32_t ib = nc_mxfp4_block_dot_i32(wb + 1, &xb_row[b]);
        float sc = __fmul_rn(nc_e8m0_half_to_f32(wb[0]), xb_row[b].d);
        acc = __fadd_rn(acc, __fmul_rn((float)ib, sc));
    }
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 4, 8));
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 2, 8));
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 1, 8));
    if (lane8 == 0) {
        size_t dst_idx = ((size_t)tk.tok_idx * (size_t)K_used + (size_t)tk.pick_k) * (size_t)moe_latent + (size_t)row;
        exp_out[dst_idx] = acc;
    }
}

#define NC_DEF_IQ3_FAST_AND_TC(TAG, SBB, UNPACK_FN, GRID_N, CONST_GRID, UNPACK_GRID_FN) \
extern "C" __global__ void __launch_bounds__(256) nc_##TAG##_hot_w1_fast( \
    const unsigned char *w1_hot, const nc_q8_block_dev *zq, const nc_hot_task_dev *tasks, \
    float *hot_h_out, int moe_latent, int n_ff_exp, int n_tasks) \
{ \
    __shared__ uint32_t s_grid[GRID_N]; \
    for (int gi = (int)threadIdx.x; gi < (GRID_N); gi += 256) s_grid[gi] = (CONST_GRID)[gi]; \
    __syncthreads(); \
    int lane8 = (int)(threadIdx.x & 7u); \
    int row = (int)blockIdx.x * 32 + (int)(threadIdx.x >> 3); \
    int task_id = (int)blockIdx.y; \
    if (row >= n_ff_exp || task_id >= n_tasks) return; \
    nc_hot_task_dev tk = tasks[task_id]; \
    int n_blocks = moe_latent >> 5; \
    size_t row_bytes = (size_t)(moe_latent >> 8) * (size_t)(SBB); \
    size_t slice_bytes = (size_t)n_ff_exp * row_bytes; \
    const unsigned char *wrow = w1_hot + (size_t)tk.slot * slice_bytes + (size_t)row * row_bytes; \
    const nc_q8_block_dev *xb_row = zq + (size_t)tk.tok_idx * (size_t)n_blocks; \
    float acc = 0.0f; \
    for (int b = lane8; b < n_blocks; b += 8) { \
        float db; int32_t ws8[8]; \
        UNPACK_GRID_FN(wrow + (size_t)(b >> 3) * (size_t)(SBB), b & 7, s_grid, &db, ws8); \
        int32_t ib_dot = nc_s8x32_dot_i32(ws8, &xb_row[b]); \
        acc = __fadd_rn(acc, __fmul_rn((float)ib_dot, __fmul_rn(db, xb_row[b].d))); \
    } \
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 4, 8)); \
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 2, 8)); \
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 1, 8)); \
    if (lane8 == 0) hot_h_out[(size_t)task_id * (size_t)n_ff_exp + (size_t)row] = nc_clamped_relu2_val(acc); \
} \
extern "C" __global__ void __launch_bounds__(256) nc_##TAG##_hot_w1q8_fast( \
    const unsigned char *w1_hot, const nc_q8_block_dev *zq, const nc_hot_task_dev *tasks, \
    nc_q8_block_dev *hot_hq_out, int moe_latent, int n_ff_exp, int n_tasks) \
{ \
    int n_qblks = n_ff_exp >> 5; \
    int task_id = (int)blockIdx.y; \
    if ((int)blockIdx.x >= n_qblks || task_id >= n_tasks) return; \
    __shared__ uint32_t s_grid[GRID_N]; \
    __shared__ float sh_h[32]; \
    for (int gi = (int)threadIdx.x; gi < (GRID_N); gi += 256) s_grid[gi] = (CONST_GRID)[gi]; \
    __syncthreads(); \
    int lane8 = (int)(threadIdx.x & 7u); \
    int r32   = (int)(threadIdx.x >> 3); \
    int row   = (int)blockIdx.x * 32 + r32; \
    nc_hot_task_dev tk = tasks[task_id]; \
    int n_blocks = moe_latent >> 5; \
    size_t row_bytes = (size_t)(moe_latent >> 8) * (size_t)(SBB); \
    size_t slice_bytes = (size_t)n_ff_exp * row_bytes; \
    const unsigned char *wrow = w1_hot + (size_t)tk.slot * slice_bytes + (size_t)row * row_bytes; \
    const nc_q8_block_dev *xb_row = zq + (size_t)tk.tok_idx * (size_t)n_blocks; \
    float acc = 0.0f; \
    for (int b = lane8; b < n_blocks; b += 8) { \
        float db; int32_t ws8[8]; \
        UNPACK_GRID_FN(wrow + (size_t)(b >> 3) * (size_t)(SBB), b & 7, s_grid, &db, ws8); \
        int32_t ib_dot = nc_s8x32_dot_i32(ws8, &xb_row[b]); \
        acc = __fadd_rn(acc, __fmul_rn((float)ib_dot, __fmul_rn(db, xb_row[b].d))); \
    } \
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 4, 8)); \
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 2, 8)); \
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 1, 8)); \
    if (lane8 == 0) sh_h[r32] = nc_clamped_relu2_val(acc); \
    __syncthreads(); \
    if (threadIdx.x < 32u) { \
        nc_warp0_quant_q8_block(sh_h, &hot_hq_out[(size_t)task_id * (size_t)n_qblks + (size_t)blockIdx.x], \
                                (int)threadIdx.x); \
    } \
} \
extern "C" __global__ void __launch_bounds__(256) nc_##TAG##_hot_w2_fast( \
    const unsigned char *w2_hot, const nc_q8_block_dev *hot_hq, const nc_hot_task_dev *tasks, \
    float *exp_out, int n_ff_exp, int moe_latent, int K_used, int n_tasks) \
{ \
    __shared__ uint32_t s_grid[GRID_N]; \
    for (int gi = (int)threadIdx.x; gi < (GRID_N); gi += 256) s_grid[gi] = (CONST_GRID)[gi]; \
    __syncthreads(); \
    int lane8 = (int)(threadIdx.x & 7u); \
    int row = (int)blockIdx.x * 32 + (int)(threadIdx.x >> 3); \
    int task_id = (int)blockIdx.y; \
    if (row >= moe_latent || task_id >= n_tasks) return; \
    nc_hot_task_dev tk = tasks[task_id]; \
    int n_blocks = n_ff_exp >> 5; \
    size_t row_bytes = (size_t)(n_ff_exp >> 8) * (size_t)(SBB); \
    size_t slice_bytes = (size_t)moe_latent * row_bytes; \
    const unsigned char *wrow = w2_hot + (size_t)tk.slot * slice_bytes + (size_t)row * row_bytes; \
    const nc_q8_block_dev *xb_row = hot_hq + (size_t)task_id * (size_t)n_blocks; \
    float acc = 0.0f; \
    for (int b = lane8; b < n_blocks; b += 8) { \
        float db; int32_t ws8[8]; \
        UNPACK_GRID_FN(wrow + (size_t)(b >> 3) * (size_t)(SBB), b & 7, s_grid, &db, ws8); \
        int32_t ib_dot = nc_s8x32_dot_i32(ws8, &xb_row[b]); \
        acc = __fadd_rn(acc, __fmul_rn((float)ib_dot, __fmul_rn(db, xb_row[b].d))); \
    } \
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 4, 8)); \
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 2, 8)); \
    acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, 1, 8)); \
    if (lane8 == 0) { \
        size_t dst_idx = ((size_t)tk.tok_idx * (size_t)K_used + (size_t)tk.pick_k) * (size_t)moe_latent + (size_t)row; \
        exp_out[dst_idx] = acc; \
    } \
} \
extern "C" __global__ void __launch_bounds__(128) nc_##TAG##_grouped_tc_w1( \
    const unsigned char *w1_hot, const nc_q8_block_dev *zq, const nc_hot_task_dev *tasks, \
    const nc_hot_tile_dev *tiles, float *hot_h_out, int moe_latent, int n_ff_exp, int n_tiles) \
{ \
    __shared__ __align__(16) int8_t sA[2][64 * 80]; \
    __shared__ __align__(16) int8_t sB[2][16 * 80]; \
    __shared__ float sWs[2][64 * 2]; \
    __shared__ float sXd[2][16 * 2]; \
    int tile_id = (int)blockIdx.y; \
    if (tile_id >= n_tiles) return; \
    nc_hot_tile_dev tl = tiles[tile_id]; \
    if (tl.n_cols <= 0) return; \
    int tid = (int)threadIdx.x; \
    int warp = tid >> 5; \
    int lane = tid & 31; \
    int row0 = (int)blockIdx.x * 64; \
    int n_blocks = moe_latent >> 5; \
    int nst = moe_latent >> 6; \
    size_t row_bytes = (size_t)(moe_latent >> 8) * (size_t)(SBB); \
    size_t slice_bytes = (size_t)n_ff_exp * row_bytes; \
    const unsigned char *wslice = w1_hot + (size_t)tl.slot * slice_bytes; \
    int ar = tid >> 1; \
    int ah = tid & 1; \
    int gr = row0 + ar; \
    auto stage_tile = [&](int st, int buf) { \
        int ks_blk = st * 2; \
        int8_t *dstA = &sA[buf][ar * 80 + ah * 32]; \
        if (gr < n_ff_exp) { \
            int b = ks_blk + ah; \
            float db; int32_t ws8[8]; \
            UNPACK_FN(wslice + (size_t)gr * row_bytes + (size_t)(b >> 3) * (size_t)(SBB), b & 7, &db, ws8); \
            sWs[buf][ar * 2 + ah] = db; \
            *(uint4 *)(dstA + 0)  = make_uint4((uint32_t)ws8[0], (uint32_t)ws8[1], (uint32_t)ws8[2], (uint32_t)ws8[3]); \
            *(uint4 *)(dstA + 16) = make_uint4((uint32_t)ws8[4], (uint32_t)ws8[5], (uint32_t)ws8[6], (uint32_t)ws8[7]); \
        } else { \
            sWs[buf][ar * 2 + ah] = 0.0f; \
            *(uint4 *)(dstA + 0)  = make_uint4(0u, 0u, 0u, 0u); \
            *(uint4 *)(dstA + 16) = make_uint4(0u, 0u, 0u, 0u); \
        } \
        if (tid < 32) { \
            int bc = tid >> 1; \
            int bh = tid & 1; \
            int8_t *dstB = &sB[buf][bc * 80 + bh * 32]; \
            if (bc < tl.n_cols) { \
                int tok = tasks[tl.task0 + bc].tok_idx; \
                const nc_q8_block_dev *xb = zq + (size_t)tok * (size_t)n_blocks + (size_t)(ks_blk + bh); \
                const uint32_t *x32 = (const uint32_t *)(xb->qs); \
                sXd[buf][bc * 2 + bh] = xb->d; \
                *(uint4 *)(dstB + 0)  = make_uint4(x32[0], x32[1], x32[2], x32[3]); \
                *(uint4 *)(dstB + 16) = make_uint4(x32[4], x32[5], x32[6], x32[7]); \
            } else { \
                sXd[buf][bc * 2 + bh] = 0.0f; \
                *(uint4 *)(dstB + 0)  = make_uint4(0u, 0u, 0u, 0u); \
                *(uint4 *)(dstB + 16) = make_uint4(0u, 0u, 0u, 0u); \
            } \
        } \
    }; \
    float acc[2][4]; \
    _Pragma("unroll") for (int nt = 0; nt < 2; nt++) _Pragma("unroll") for (int e = 0; e < 4; e++) acc[nt][e] = 0.0f; \
    stage_tile(0, 0); \
    __syncthreads(); \
    for (int st = 0; st < nst; st++) { \
        int cur = st & 1; \
        if (st + 1 < nst) stage_tile(st + 1, cur ^ 1); \
        _Pragma("unroll") \
        for (int kb = 0; kb < 2; kb++) { \
            unsigned af[4], bf[4]; \
            nc_i8_ldsm_x4(af[0], af[1], af[2], af[3], &sA[cur][(warp * 16 + (lane & 15)) * 80 + kb * 32 + (lane >> 4) * 16]); \
            nc_i8_ldsm_x4(bf[0], bf[1], bf[2], bf[3], &sB[cur][((lane & 7) + ((lane >> 4) << 3)) * 80 + kb * 32 + ((lane >> 3) & 1) * 16]); \
            float ws0 = sWs[cur][(warp * 16 + (lane >> 2) + 0) * 2 + kb]; \
            float ws1 = sWs[cur][(warp * 16 + (lane >> 2) + 8) * 2 + kb]; \
            _Pragma("unroll") \
            for (int nt = 0; nt < 2; nt++) { \
                const unsigned *b = &bf[nt * 2]; \
                int c[4] = { 0, 0, 0, 0 }; \
                nc_i8_mma32(c, af[0], af[1], af[2], af[3], b[0], b[1]); \
                float xd0 = sXd[cur][(nt * 8 + (lane & 3) * 2 + 0) * 2 + kb]; \
                float xd1 = sXd[cur][(nt * 8 + (lane & 3) * 2 + 1) * 2 + kb]; \
                acc[nt][0] += ws0 * xd0 * (float)c[0]; \
                acc[nt][1] += ws0 * xd1 * (float)c[1]; \
                acc[nt][2] += ws1 * xd0 * (float)c[2]; \
                acc[nt][3] += ws1 * xd1 * (float)c[3]; \
            } \
        } \
        __syncthreads(); \
    } \
    _Pragma("unroll") \
    for (int nt = 0; nt < 2; nt++) { \
        _Pragma("unroll") \
        for (int e = 0; e < 4; e++) { \
            int r = row0 + warp * 16 + (lane >> 2) + (e >> 1) * 8; \
            int c = nt * 8 + (lane & 3) * 2 + (e & 1); \
            if (r < n_ff_exp && c < tl.n_cols) \
                hot_h_out[(size_t)(tl.task0 + c) * (size_t)n_ff_exp + (size_t)r] = nc_fast_crelu2(acc[nt][e]); \
        } \
    } \
} \
extern "C" __global__ void __launch_bounds__(128) nc_##TAG##_grouped_tc_w2( \
    const unsigned char *w2_hot, const nc_q8_block_dev *hot_hq, const nc_hot_task_dev *tasks, \
    const nc_hot_tile_dev *tiles, float *exp_out, int n_ff_exp, int moe_latent, int K_used, int n_tiles) \
{ \
    __shared__ __align__(16) int8_t sA[2][64 * 80]; \
    __shared__ __align__(16) int8_t sB[2][16 * 80]; \
    __shared__ float sWs[2][64 * 2]; \
    __shared__ float sXd[2][16 * 2]; \
    int tile_id = (int)blockIdx.y; \
    if (tile_id >= n_tiles) return; \
    nc_hot_tile_dev tl = tiles[tile_id]; \
    if (tl.n_cols <= 0) return; \
    int tid = (int)threadIdx.x; \
    int warp = tid >> 5; \
    int lane = tid & 31; \
    int row0 = (int)blockIdx.x * 64; \
    int n_blocks = n_ff_exp >> 5; \
    int nst = n_ff_exp >> 6; \
    size_t row_bytes = (size_t)(n_ff_exp >> 8) * (size_t)(SBB); \
    size_t slice_bytes = (size_t)moe_latent * row_bytes; \
    const unsigned char *wslice = w2_hot + (size_t)tl.slot * slice_bytes; \
    int ar = tid >> 1; \
    int ah = tid & 1; \
    int gr = row0 + ar; \
    auto stage_tile = [&](int st, int buf) { \
        int ks_blk = st * 2; \
        int8_t *dstA = &sA[buf][ar * 80 + ah * 32]; \
        if (gr < moe_latent) { \
            int b = ks_blk + ah; \
            float db; int32_t ws8[8]; \
            UNPACK_FN(wslice + (size_t)gr * row_bytes + (size_t)(b >> 3) * (size_t)(SBB), b & 7, &db, ws8); \
            sWs[buf][ar * 2 + ah] = db; \
            *(uint4 *)(dstA + 0)  = make_uint4((uint32_t)ws8[0], (uint32_t)ws8[1], (uint32_t)ws8[2], (uint32_t)ws8[3]); \
            *(uint4 *)(dstA + 16) = make_uint4((uint32_t)ws8[4], (uint32_t)ws8[5], (uint32_t)ws8[6], (uint32_t)ws8[7]); \
        } else { \
            sWs[buf][ar * 2 + ah] = 0.0f; \
            *(uint4 *)(dstA + 0)  = make_uint4(0u, 0u, 0u, 0u); \
            *(uint4 *)(dstA + 16) = make_uint4(0u, 0u, 0u, 0u); \
        } \
        if (tid < 32) { \
            int bc = tid >> 1; \
            int bh = tid & 1; \
            int8_t *dstB = &sB[buf][bc * 80 + bh * 32]; \
            if (bc < tl.n_cols) { \
                const nc_q8_block_dev *xb = hot_hq + (size_t)(tl.task0 + bc) * (size_t)n_blocks + (size_t)(ks_blk + bh); \
                const uint32_t *x32 = (const uint32_t *)(xb->qs); \
                sXd[buf][bc * 2 + bh] = xb->d; \
                *(uint4 *)(dstB + 0)  = make_uint4(x32[0], x32[1], x32[2], x32[3]); \
                *(uint4 *)(dstB + 16) = make_uint4(x32[4], x32[5], x32[6], x32[7]); \
            } else { \
                sXd[buf][bc * 2 + bh] = 0.0f; \
                *(uint4 *)(dstB + 0)  = make_uint4(0u, 0u, 0u, 0u); \
                *(uint4 *)(dstB + 16) = make_uint4(0u, 0u, 0u, 0u); \
            } \
        } \
    }; \
    float acc[2][4]; \
    _Pragma("unroll") for (int nt = 0; nt < 2; nt++) _Pragma("unroll") for (int e = 0; e < 4; e++) acc[nt][e] = 0.0f; \
    stage_tile(0, 0); \
    __syncthreads(); \
    for (int st = 0; st < nst; st++) { \
        int cur = st & 1; \
        if (st + 1 < nst) stage_tile(st + 1, cur ^ 1); \
        _Pragma("unroll") \
        for (int kb = 0; kb < 2; kb++) { \
            unsigned af[4], bf[4]; \
            nc_i8_ldsm_x4(af[0], af[1], af[2], af[3], &sA[cur][(warp * 16 + (lane & 15)) * 80 + kb * 32 + (lane >> 4) * 16]); \
            nc_i8_ldsm_x4(bf[0], bf[1], bf[2], bf[3], &sB[cur][((lane & 7) + ((lane >> 4) << 3)) * 80 + kb * 32 + ((lane >> 3) & 1) * 16]); \
            float ws0 = sWs[cur][(warp * 16 + (lane >> 2) + 0) * 2 + kb]; \
            float ws1 = sWs[cur][(warp * 16 + (lane >> 2) + 8) * 2 + kb]; \
            _Pragma("unroll") \
            for (int nt = 0; nt < 2; nt++) { \
                const unsigned *b = &bf[nt * 2]; \
                int c[4] = { 0, 0, 0, 0 }; \
                nc_i8_mma32(c, af[0], af[1], af[2], af[3], b[0], b[1]); \
                float xd0 = sXd[cur][(nt * 8 + (lane & 3) * 2 + 0) * 2 + kb]; \
                float xd1 = sXd[cur][(nt * 8 + (lane & 3) * 2 + 1) * 2 + kb]; \
                acc[nt][0] += ws0 * xd0 * (float)c[0]; \
                acc[nt][1] += ws0 * xd1 * (float)c[1]; \
                acc[nt][2] += ws1 * xd0 * (float)c[2]; \
                acc[nt][3] += ws1 * xd1 * (float)c[3]; \
            } \
        } \
        __syncthreads(); \
    } \
    _Pragma("unroll") \
    for (int nt = 0; nt < 2; nt++) { \
        _Pragma("unroll") \
        for (int e = 0; e < 4; e++) { \
            int r = row0 + warp * 16 + (lane >> 2) + (e >> 1) * 8; \
            int c = nt * 8 + (lane & 3) * 2 + (e & 1); \
            if (r < moe_latent && c < tl.n_cols) { \
                nc_hot_task_dev tk = tasks[tl.task0 + c]; \
                size_t dst_idx = ((size_t)tk.tok_idx * (size_t)K_used + (size_t)tk.pick_k) * (size_t)moe_latent + (size_t)r; \
                exp_out[dst_idx] = acc[nt][e]; \
            } \
        } \
    } \
}

NC_DEF_IQ3_FAST_AND_TC(iq3_xxs, 98u,  nc_iq3xxs_unpack32_s8, 256, c_nc_iq3xxs_grid, nc_iq3xxs_unpack32_s8_grid)
NC_DEF_IQ3_FAST_AND_TC(iq3_s,   110u, nc_iq3s_unpack32_s8,   512, c_nc_iq3s_grid,   nc_iq3s_unpack32_s8_grid)
#undef NC_DEF_IQ3_FAST_AND_TC

// -----------------------------------------------------------------------------
// 10. NemoChonk 0-ULP Host-Chain Twin LoRA Kernels (matching kernels_nc.metal)
// -----------------------------------------------------------------------------
extern "C" __global__ void nc_lora_t(const float *x, const float *A, float *tb,
                                     int n_in, int r, int T) {
    const int k = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int t = (int)blockIdx.y;
    if (k >= r || t >= T) return;
    const float *ak = A + (size_t)k * (size_t)n_in;
    const float *xr = x + (size_t)t * (size_t)n_in;
    float acc = 0.0f;
    for (int i = 0; i < n_in; i++) acc = __fmaf_rn(ak[i], xr[i], acc);
    tb[(size_t)t * (size_t)r + (size_t)k] = acc;
}

extern "C" __global__ void nc_lora_y(const float *tb, const float *B, float *y,
                                     int r, int n_out, int T, float s) {
    const int j = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int t = (int)blockIdx.y;
    if (j >= n_out || t >= T) return;
    const float *bj = B + (size_t)j * (size_t)r;
    const float *tr = tb + (size_t)t * (size_t)r;
    float *yr = y + (size_t)t * (size_t)n_out;
    float acc = 0.0f;
    for (int k = 0; k < r; k++) acc = __fmaf_rn(bj[k], tr[k], acc);
    yr[j] = __fmaf_rn(s, acc, yr[j]);
}

// -----------------------------------------------------------------------------
// 11. Paged 16K-Chunk FP8 (E4M3FN) Sparse-MQA Store & Gather Kernels
//     (Lossless KV-to-MoE VRAM lending: chunks may live in GDDR7 or pinned RAM)
// -----------------------------------------------------------------------------
extern "C" __global__ void nc_mqa_store_fp8_paged(
    const float *k_in,
    const float *v_in,
    const float *idx_k_in,
    const unsigned long long *chunk_bases,
    unsigned long long layer_off,
    unsigned long long k_layer_b,
    unsigned long long v_layer_b,
    unsigned char *idx_k_fp8_cache,
    float *idx_k_scale_cache,
    int head_dim,
    int idx_dim,
    int chunk_shift,
    int pos,
    int T)
{
    __shared__ float sm_abs[256];
    __shared__ float sm_sc[5];
    __shared__ float sm_isc[5];

    int t   = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (t >= T) return;

    int gw = head_dim < 128 ? head_dim : 128;
    const float *kt  = k_in + (size_t)t * (size_t)head_dim;
    const float *vt  = v_in + (size_t)t * (size_t)head_dim;
    const float *ikt = idx_k_in + (size_t)t * (size_t)idx_dim;

    sm_abs[tid] = (tid < head_dim) ? fabsf(kt[tid]) : 0.0f;
    __syncthreads();
    if (tid == 0) {
        float a0 = 0.0f, a1 = 0.0f;
        for (int i = 0; i < gw; i++) if (sm_abs[i] > a0) a0 = sm_abs[i];
        for (int i = gw; i < head_dim; i++) if (sm_abs[i] > a1) a1 = sm_abs[i];
        sm_sc[0]  = nc_fp8_group_scale(a0);
        sm_sc[1]  = (head_dim > gw) ? nc_fp8_group_scale(a1) : 0.0f;
        sm_isc[0] = (sm_sc[0] != 0.0f) ? __fdiv_rn(1.0f, sm_sc[0]) : 0.0f;
        sm_isc[1] = (sm_sc[1] != 0.0f) ? __fdiv_rn(1.0f, sm_sc[1]) : 0.0f;
    }
    __syncthreads();

    sm_abs[tid] = (tid < head_dim) ? fabsf(vt[tid]) : 0.0f;
    __syncthreads();
    if (tid == 0) {
        float a0 = 0.0f, a1 = 0.0f;
        for (int i = 0; i < gw; i++) if (sm_abs[i] > a0) a0 = sm_abs[i];
        for (int i = gw; i < head_dim; i++) if (sm_abs[i] > a1) a1 = sm_abs[i];
        sm_sc[2]  = nc_fp8_group_scale(a0);
        sm_sc[3]  = (head_dim > gw) ? nc_fp8_group_scale(a1) : 0.0f;
        sm_isc[2] = (sm_sc[2] != 0.0f) ? __fdiv_rn(1.0f, sm_sc[2]) : 0.0f;
        sm_isc[3] = (sm_sc[3] != 0.0f) ? __fdiv_rn(1.0f, sm_sc[3]) : 0.0f;
    }
    __syncthreads();

    sm_abs[tid] = (tid < idx_dim) ? fabsf(ikt[tid]) : 0.0f;
    __syncthreads();
    if (tid == 0) {
        float ai = 0.0f;
        for (int i = 0; i < idx_dim; i++) if (sm_abs[i] > ai) ai = sm_abs[i];
        sm_sc[4]  = nc_fp8_group_scale(ai);
        sm_isc[4] = (sm_sc[4] != 0.0f) ? __fdiv_rn(1.0f, sm_sc[4]) : 0.0f;
    }
    __syncthreads();

    int abs_pos    = pos + t;
    size_t row_pos = (size_t)abs_pos;
    int cid        = abs_pos >> chunk_shift;
    size_t crow    = (size_t)(abs_pos & ((1 << chunk_shift) - 1));
    unsigned char *cbase = (unsigned char *)(uintptr_t)chunk_bases[cid] + (size_t)layer_off;
    unsigned char *k_dst = cbase + crow * (size_t)head_dim;
    unsigned char *v_dst = cbase + (size_t)k_layer_b + crow * (size_t)head_dim;
    float *sc_dst        = (float *)(cbase + (size_t)k_layer_b + (size_t)v_layer_b) + crow * 4u;

    if (tid < 4) {
        sc_dst[tid] = sm_sc[tid];
    }
    if (tid == 0) {
        idx_k_scale_cache[row_pos] = sm_sc[4];
    }
    for (int d = tid; d < head_dim; d += 256) {
        int g = (d >= gw) ? 1 : 0;
        k_dst[d] = nc_f32_to_e4m3fn(__fmul_rn(kt[d], sm_isc[g]));
        v_dst[d] = nc_f32_to_e4m3fn(__fmul_rn(vt[d], sm_isc[2 + g]));
    }
    for (int d = tid; d < idx_dim; d += 256) {
        idx_k_fp8_cache[row_pos * (size_t)idx_dim + (size_t)d] =
            nc_f32_to_e4m3fn(__fmul_rn(ikt[d], sm_isc[4]));
    }
}

extern "C" __global__ void nc_mqa_sparse_attn_paged(
    const float *q_in,
    const unsigned long long *chunk_bases,
    unsigned long long layer_off,
    unsigned long long k_layer_b,
    unsigned long long v_layer_b,
    const int32_t *sel_keys,
    float *attn_out,
    int n_head,
    int head_dim,
    int idx_topk,
    int chunk_shift,
    int pos,
    int T)
{
    extern __shared__ float sm_scores[];
    __shared__ float sm_wmax[8];
    __shared__ float sm_gmax;
    __shared__ float sm_inv_sum;

    int h    = (int)blockIdx.x;
    int t    = (int)blockIdx.y;
    int tid  = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    if (h >= n_head || t >= T) return;

    int seq_len    = pos + t + 1;
    bool is_sparse = (seq_len > idx_topk);
    int n_keys     = is_sparse ? idx_topk : seq_len;
    int gw         = head_dim < 128 ? head_dim : 128;
    int cmask      = (1 << chunk_shift) - 1;
    float scale    = __fdiv_rn(1.0f, __fsqrt_rn((float)head_dim));

    const float *qh = q_in + ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)head_dim;
    const int32_t *tkeys = sel_keys + (size_t)t * (size_t)idx_topk;

    float local_max = -1e38f;
    for (int i = warp; i < n_keys; i += 8) {
        int tau = is_sparse ? tkeys[i] : i;
        int cid = tau >> chunk_shift;
        size_t crow = (size_t)(tau & cmask);
        const unsigned char *cbase = (const unsigned char *)(uintptr_t)chunk_bases[cid] + (size_t)layer_off;
        const unsigned char *kt = cbase + crow * (size_t)head_dim;
        const float *ksc = (const float *)(cbase + (size_t)k_layer_b + (size_t)v_layer_b) + crow * 4u;
        float ks0 = ksc[0];
        float ks1 = ksc[1];

        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            float kv = __fmul_rn(nc_e4m3fn_to_f32(kt[d]), (d >= gw) ? ks1 : ks0);
            dot = __fadd_rn(dot, __fmul_rn(qh[d], kv));
        }
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 16));
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 8));
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 4));
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 2));
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 1));
        if (lane == 0) {
            float sc = __fmul_rn(dot, scale);
            sm_scores[i] = sc;
            if (sc > local_max) local_max = sc;
        }
    }
    if (lane == 0) sm_wmax[warp] = local_max;
    __syncthreads();

    if (tid == 0) {
        float gm = sm_wmax[0];
        for (int w = 1; w < 8; w++) if (sm_wmax[w] > gm) gm = sm_wmax[w];
        sm_gmax = gm;
    }
    __syncthreads();

    float gm = sm_gmax;
    for (int i = tid; i < n_keys; i += 256) {
        sm_scores[i] = nc_p_expf(__fsub_rn(sm_scores[i], gm));
    }
    __syncthreads();

    if (tid == 0) {
        double zsum = 0.0;
        for (int i = 0; i < n_keys; i++) zsum = __dadd_rn(zsum, (double)sm_scores[i]);
        sm_inv_sum = __fdiv_rn(1.0f, __double2float_rn(zsum));
    }
    __syncthreads();

    float inv_z = sm_inv_sum;
    float *odst = attn_out + ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)head_dim;
    for (int d = tid; d < head_dim; d += 256) {
        int vg = (d >= gw) ? 3 : 2;
        float acc = 0.0f;
        for (int i = 0; i < n_keys; i++) {
            int tau = is_sparse ? tkeys[i] : i;
            int cid = tau >> chunk_shift;
            size_t crow = (size_t)(tau & cmask);
            const unsigned char *cbase = (const unsigned char *)(uintptr_t)chunk_bases[cid] + (size_t)layer_off;
            const float *ksc = (const float *)(cbase + (size_t)k_layer_b + (size_t)v_layer_b) + crow * 4u;
            float vs = ksc[vg];
            const unsigned char *vt = cbase + (size_t)k_layer_b + crow * (size_t)head_dim;
            float vv = __fmul_rn(nc_e4m3fn_to_f32(vt[d]), vs);
            acc = __fadd_rn(acc, __fmul_rn(sm_scores[i], vv));
        }
        odst[d] = __fmul_rn(acc, inv_z);
    }
}

extern "C" __global__ void nc_mqa_sparse_attn_fast_paged(
    const float *q_in,
    const unsigned long long *chunk_bases,
    unsigned long long layer_off,
    unsigned long long k_layer_b,
    unsigned long long v_layer_b,
    const int32_t *sel_keys,
    float *attn_out,
    int n_head,
    int head_dim,
    int idx_topk,
    int chunk_shift,
    int pos,
    int T)
{
    extern __shared__ float sm_scores[];
    __shared__ float sm_wmax[8];
    __shared__ float sm_wsum[8];
    __shared__ float sm_gmax;
    __shared__ float sm_inv_sum;

    int h    = (int)blockIdx.x;
    int t    = (int)blockIdx.y;
    int tid  = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    if (h >= n_head || t >= T) return;

    int seq_len    = pos + t + 1;
    bool is_sparse = (seq_len > idx_topk);
    int n_keys     = is_sparse ? idx_topk : seq_len;
    int gw         = head_dim < 128 ? head_dim : 128;
    int cmask      = (1 << chunk_shift) - 1;
    float scale    = rsqrtf((float)head_dim);

    const float *qh = q_in + ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)head_dim;
    const int32_t *tkeys = sel_keys + (size_t)t * (size_t)idx_topk;

    float local_max = -1e38f;
    for (int i = warp; i < n_keys; i += 8) {
        int tau = is_sparse ? tkeys[i] : i;
        int cid = tau >> chunk_shift;
        size_t crow = (size_t)(tau & cmask);
        const unsigned char *cbase = (const unsigned char *)(uintptr_t)chunk_bases[cid] + (size_t)layer_off;
        const unsigned char *kt = cbase + crow * (size_t)head_dim;
        const float *ksc = (const float *)(cbase + (size_t)k_layer_b + (size_t)v_layer_b) + crow * 4u;
        float ks0 = ksc[0];
        float ks1 = ksc[1];

        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            float kv = nc_e4m3fn_to_f32(kt[d]) * ((d >= gw) ? ks1 : ks0);
            dot += qh[d] * kv;
        }
        for (int off = 16; off > 0; off >>= 1)
            dot += __shfl_down_sync(0xffffffffu, dot, off);
        if (lane == 0) {
            float sc = dot * scale;
            sm_scores[i] = sc;
            if (sc > local_max) local_max = sc;
        }
    }
    if (lane == 0) sm_wmax[warp] = local_max;
    __syncthreads();

    if (warp == 0) {
        float gm = (lane < 8) ? sm_wmax[lane] : -1e38f;
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 4));
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 2));
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 1));
        if (lane == 0) sm_gmax = gm;
    }
    __syncthreads();

    float gm = sm_gmax;
    float psum = 0.0f;
    for (int i = tid; i < n_keys; i += 256) {
        float p = nc_fast_expf(sm_scores[i] - gm);
        sm_scores[i] = p;
        psum += p;
    }
    for (int off = 16; off > 0; off >>= 1)
        psum += __shfl_xor_sync(0xffffffffu, psum, off);
    if (lane == 0) sm_wsum[warp] = psum;
    __syncthreads();

    if (warp == 0) {
        float zs = (lane < 8) ? sm_wsum[lane] : 0.0f;
        zs += __shfl_xor_sync(0xffffffffu, zs, 4);
        zs += __shfl_xor_sync(0xffffffffu, zs, 2);
        zs += __shfl_xor_sync(0xffffffffu, zs, 1);
        if (lane == 0) sm_inv_sum = 1.0f / zs;
    }
    __syncthreads();

    float inv_z = sm_inv_sum;
    float *odst = attn_out + ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)head_dim;
    if (head_dim <= 128) {
        __shared__ float sm_vhalf[128];
        int d = tid & 127;
        int half = tid >> 7;
        float acc = 0.0f;
        if (d < head_dim) {
            int vg = (d >= gw) ? 3 : 2;
            for (int i = half; i < n_keys; i += 2) {
                int tau = is_sparse ? tkeys[i] : i;
                int cid = tau >> chunk_shift;
                size_t crow = (size_t)(tau & cmask);
                const unsigned char *cbase = (const unsigned char *)(uintptr_t)chunk_bases[cid] + (size_t)layer_off;
                const float *ksc = (const float *)(cbase + (size_t)k_layer_b + (size_t)v_layer_b) + crow * 4u;
                float vs = ksc[vg];
                const unsigned char *vt = cbase + (size_t)k_layer_b + crow * (size_t)head_dim;
                acc += sm_scores[i] * (nc_e4m3fn_to_f32(vt[d]) * vs);
            }
            if (half == 1) sm_vhalf[d] = acc;
        }
        __syncthreads();
        if (half == 0 && d < head_dim) {
            odst[d] = (acc + sm_vhalf[d]) * inv_z;
        }
    } else {
        for (int d = tid; d < head_dim; d += 256) {
            int vg = (d >= gw) ? 3 : 2;
            float acc = 0.0f;
            for (int i = 0; i < n_keys; i++) {
                int tau = is_sparse ? tkeys[i] : i;
                int cid = tau >> chunk_shift;
                size_t crow = (size_t)(tau & cmask);
                const unsigned char *cbase = (const unsigned char *)(uintptr_t)chunk_bases[cid] + (size_t)layer_off;
                const float *ksc = (const float *)(cbase + (size_t)k_layer_b + (size_t)v_layer_b) + crow * 4u;
                float vs = ksc[vg];
                const unsigned char *vt = cbase + (size_t)k_layer_b + crow * (size_t)head_dim;
                acc += sm_scores[i] * (nc_e4m3fn_to_f32(vt[d]) * vs);
            }
            odst[d] = acc * inv_z;
        }
    }
}

extern "C" __global__ void nc_mtp_mqa_store_bf16_paged(
    const float *k_in,
    const float *v_in,
    const float *idx_k_ln,
    const uint64_t *chunk_bases,
    uint64_t mtp_k_off,
    uint64_t mtp_v_off,
    unsigned char *idx_k_fp8_cache,
    float *idx_k_scale_cache,
    int head_dim,
    int idx_dim,
    int chunk_shift,
    int pos,
    int T)
{
    __shared__ float sm_abs[256];
    __shared__ float sm_inv_sc;
    int t   = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    if (t >= T) return;

    int p     = pos + t;
    int cid   = p >> chunk_shift;
    size_t cr = (size_t)(p & ((1 << chunk_shift) - 1));
    uint64_t cbase  = chunk_bases[cid];
    const float *kr = k_in + (size_t)t * (size_t)head_dim;
    const float *vr = v_in + (size_t)t * (size_t)head_dim;
    uint16_t *kdst  = (uint16_t *)(uintptr_t)(cbase + mtp_k_off) + cr * (size_t)head_dim;
    uint16_t *vdst  = (uint16_t *)(uintptr_t)(cbase + mtp_v_off) + cr * (size_t)head_dim;
    for (int d = tid; d < head_dim; d += 256) {
        kdst[d] = nc_f32_to_bf16_rne(kr[d]);
        vdst[d] = nc_f32_to_bf16_rne(vr[d]);
    }

    const float *ikr = idx_k_ln + (size_t)t * (size_t)idx_dim;
    sm_abs[tid] = (tid < idx_dim) ? fabsf(ikr[tid]) : 0.0f;
    __syncthreads();
    if (tid == 0) {
        float am = 0.0f;
        for (int i = 0; i < idx_dim; i++) if (sm_abs[i] > am) am = sm_abs[i];
        float sc = nc_fp8_group_scale(am);
        idx_k_scale_cache[p] = sc;
        sm_inv_sc = (sc != 0.0f) ? __fdiv_rn(1.0f, sc) : 0.0f;
    }
    __syncthreads();
    float isc = sm_inv_sc;
    unsigned char *ik_dst = idx_k_fp8_cache + (size_t)p * (size_t)idx_dim;
    for (int d = tid; d < idx_dim; d += 256) {
        ik_dst[d] = nc_f32_to_e4m3fn(__fmul_rn(ikr[d], isc));
    }
}

extern "C" __global__ void nc_mtp_mqa_attn_bf16_paged(
    const float *q_in,
    const uint64_t *chunk_bases,
    uint64_t mtp_k_off,
    uint64_t mtp_v_off,
    const int32_t *sel_keys,
    float *attn_out,
    int n_head,
    int head_dim,
    int idx_topk,
    int chunk_shift,
    int pos,
    int T)
{
    extern __shared__ float sm_scores[];
    __shared__ float sm_wmax[8];
    __shared__ float sm_gmax;
    __shared__ float sm_inv_sum;

    int h    = (int)blockIdx.x;
    int t    = (int)blockIdx.y;
    int tid  = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    if (h >= n_head || t >= T) return;

    int seq_len    = pos + t + 1;
    bool is_sparse = (seq_len > idx_topk);
    int n_keys     = is_sparse ? idx_topk : seq_len;
    int cmask      = (1 << chunk_shift) - 1;
    float scale    = __fdiv_rn(1.0f, __fsqrt_rn((float)head_dim));

    const float *qh = q_in + ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)head_dim;
    const int32_t *tkeys = sel_keys + (size_t)t * (size_t)idx_topk;

    float local_max = -1e38f;
    for (int i = warp; i < n_keys; i += 8) {
        int tau = is_sparse ? tkeys[i] : i;
        int cid = tau >> chunk_shift;
        size_t cr = (size_t)(tau & cmask);
        const uint16_t *kt = (const uint16_t *)(uintptr_t)(chunk_bases[cid] + mtp_k_off) + cr * (size_t)head_dim;
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            dot = __fadd_rn(dot, __fmul_rn(qh[d], nc_bf16_to_f32(kt[d])));
        }
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 16));
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 8));
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 4));
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 2));
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 1));
        if (lane == 0) {
            float sc = __fmul_rn(dot, scale);
            sm_scores[i] = sc;
            if (sc > local_max) local_max = sc;
        }
    }
    if (lane == 0) sm_wmax[warp] = local_max;
    __syncthreads();

    if (tid == 0) {
        float gm = sm_wmax[0];
        for (int w = 1; w < 8; w++) if (sm_wmax[w] > gm) gm = sm_wmax[w];
        sm_gmax = gm;
    }
    __syncthreads();

    float gm = sm_gmax;
    for (int i = tid; i < n_keys; i += 256) {
        sm_scores[i] = nc_p_expf(__fsub_rn(sm_scores[i], gm));
    }
    __syncthreads();

    if (tid == 0) {
        double zsum = 0.0;
        for (int i = 0; i < n_keys; i++) zsum = __dadd_rn(zsum, (double)sm_scores[i]);
        sm_inv_sum = __fdiv_rn(1.0f, __double2float_rn(zsum));
    }
    __syncthreads();

    float inv_z = sm_inv_sum;
    float *odst = attn_out + ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)head_dim;
    for (int d = tid; d < head_dim; d += 256) {
        float acc = 0.0f;
        for (int i = 0; i < n_keys; i++) {
            int tau = is_sparse ? tkeys[i] : i;
            int cid = tau >> chunk_shift;
            size_t cr = (size_t)(tau & cmask);
            const uint16_t *vt = (const uint16_t *)(uintptr_t)(chunk_bases[cid] + mtp_v_off) + cr * (size_t)head_dim;
            float vv = nc_bf16_to_f32(vt[d]);
            acc = __fadd_rn(acc, __fmul_rn(sm_scores[i], vv));
        }
        odst[d] = __fmul_rn(acc, inv_z);
    }
}

// 1-CTA (256-thread) device greedy argmax matching sample_argmax(x, n) bit-for-bit
// across ties (lowest index wins) and NaNs (x[0] == NaN returns 0; interior NaNs ignored).
extern "C" __global__ void __launch_bounds__(256) nc_argmax_f32(
    const float *x,
    int32_t *out_idx,
    int n)
{
    int tid = (int)threadIdx.x;
    if (n <= 0) {
        if (tid == 0) out_idx[0] = 0;
        return;
    }
    float x0 = x[0];
    if (!(x0 == x0)) {
        if (tid == 0) out_idx[0] = 0;
        return;
    }
    __shared__ float sv[256];
    __shared__ int   si[256];
    float best_v = x0;
    int   best_i = 0;
    for (int i = tid; i < n; i += 256) {
        float v = x[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    sv[tid] = best_v;
    si[tid] = best_i;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            float ov = sv[tid + off];
            int   oi = si[tid + off];
            if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) {
                sv[tid] = ov;
                si[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_idx[0] = si[0];
}

// -----------------------------------------------------------------------------
// 12. Frontier Wave B: 0-ULP Exact INT8 Tensor-Core MoE Team Kernels (T = 2..15 & wp != NULL)
//     8-warp split-K register-direct mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
//     with exact ((P0+P4)+(P2+P6)) + ((P1+P5)+(P3+P7)) tree reduction matching
//     nc_{mxfp4,iq3_xxs,iq3_s}_hot_{w1q8,w2}_fast and CPU AVX-512 VNNI bit-for-bit.
// -----------------------------------------------------------------------------
extern "C" __global__ void __launch_bounds__(256) nc_mxfp4_team_tc_w1q8_exact(
    const unsigned char *w1_hot,
    const nc_q8_block_dev *zq,
    const nc_hot_task_dev *tasks,
    const nc_hot_tile_dev *tiles,
    nc_q8_block_dev *hot_hq_out,
    int moe_latent,
    int n_ff_exp,
    int n_tiles)
{
    int n_qblks = n_ff_exp >> 5;
    int tile_id = (int)blockIdx.y;
    if ((int)blockIdx.x >= n_qblks || tile_id >= n_tiles) return;
    nc_hot_tile_dev tl = tiles[tile_id];
    if (tl.n_cols <= 0) return;

    __shared__ float P[8][32][17];
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;   // 0..7 == lane8 in nc_mxfp4_hot_w1q8_fast!
    const int lane = tid & 31;
    const int gid  = lane >> 2;  // 0..7
    const int tig  = lane & 3;   // 0..3
    const int row0 = (int)blockIdx.x * 32;

    const int n_blocks = moe_latent >> 5;
    const size_t row_bytes   = (size_t)n_blocks * 17u;
    const size_t slice_bytes = (size_t)n_ff_exp * row_bytes;
    const unsigned char *wslice = w1_hot + (size_t)tl.slot * slice_bytes;
    const int n_nt = (tl.n_cols > 8) ? 2 : 1;

    float acc[2][2][4];
    #pragma unroll
    for (int mt = 0; mt < 2; mt++)
        #pragma unroll
        for (int nt = 0; nt < 2; nt++)
            #pragma unroll
            for (int e = 0; e < 4; e++) acc[mt][nt][e] = 0.0f;

    for (int b = warp; b < n_blocks; b += 8) {
        unsigned bf[2][2];
        float xdv[2][2];
        #pragma unroll
        for (int nt = 0; nt < 2; nt++) {
            bf[nt][0] = 0u; bf[nt][1] = 0u;
            float xdg = 0.0f;
            if (nt < n_nt) {
                int col = nt * 8 + gid;
                if (col < tl.n_cols) {
                    int tok = tasks[tl.task0 + col].tok_idx;
                    const nc_q8_block_dev *xb = zq + (size_t)tok * (size_t)n_blocks + (size_t)b;
                    const uint32_t *x32 = (const uint32_t *)(xb->qs);
                    bf[nt][0] = x32[tig];
                    bf[nt][1] = x32[4 + tig];
                    xdg = xb->d;
                }
            }
            xdv[nt][0] = __shfl_sync(0xffffffffu, xdg, (2 * tig) << 2);
            xdv[nt][1] = __shfl_sync(0xffffffffu, xdg, (2 * tig + 1) << 2);
        }

        #pragma unroll
        for (int mt = 0; mt < 2; mt++) {
            int r0 = row0 + mt * 16 + gid;
            int r1 = r0 + 8;
            const unsigned char *wb0 = wslice + (size_t)r0 * row_bytes + (size_t)b * 17u;
            const unsigned char *wb1 = wslice + (size_t)r1 * row_bytes + (size_t)b * 17u;
            float ws0 = nc_e8m0_half_to_f32(wb0[0]);
            float ws1 = nc_e8m0_half_to_f32(wb1[0]);
            uint32_t a0_b0 = wb0[1 + 4 * tig + 0], a0_b1 = wb0[1 + 4 * tig + 1];
            uint32_t a0_b2 = wb0[1 + 4 * tig + 2], a0_b3 = wb0[1 + 4 * tig + 3];
            uint32_t a1_b0 = wb1[1 + 4 * tig + 0], a1_b1 = wb1[1 + 4 * tig + 1];
            uint32_t a1_b2 = wb1[1 + 4 * tig + 2], a1_b3 = wb1[1 + 4 * tig + 3];
            unsigned af0 = nc_e2m1_s8_reg(a0_b0 & 0xFu) | (nc_e2m1_s8_reg(a0_b1 & 0xFu) << 8)
                         | (nc_e2m1_s8_reg(a0_b2 & 0xFu) << 16) | (nc_e2m1_s8_reg(a0_b3 & 0xFu) << 24);
            unsigned af2 = nc_e2m1_s8_reg(a0_b0 >> 4) | (nc_e2m1_s8_reg(a0_b1 >> 4) << 8)
                         | (nc_e2m1_s8_reg(a0_b2 >> 4) << 16) | (nc_e2m1_s8_reg(a0_b3 >> 4) << 24);
            unsigned af1 = nc_e2m1_s8_reg(a1_b0 & 0xFu) | (nc_e2m1_s8_reg(a1_b1 & 0xFu) << 8)
                         | (nc_e2m1_s8_reg(a1_b2 & 0xFu) << 16) | (nc_e2m1_s8_reg(a1_b3 & 0xFu) << 24);
            unsigned af3 = nc_e2m1_s8_reg(a1_b0 >> 4) | (nc_e2m1_s8_reg(a1_b1 >> 4) << 8)
                         | (nc_e2m1_s8_reg(a1_b2 >> 4) << 16) | (nc_e2m1_s8_reg(a1_b3 >> 4) << 24);

            #pragma unroll
            for (int nt = 0; nt < 2; nt++) {
                if (nt < n_nt) {
                    int ci[4] = { 0, 0, 0, 0 };
                    nc_i8_mma32(ci, af0, af1, af2, af3, bf[nt][0], bf[nt][1]);
                    acc[mt][nt][0] = __fadd_rn(acc[mt][nt][0], __fmul_rn((float)ci[0], __fmul_rn(ws0, xdv[nt][0])));
                    acc[mt][nt][1] = __fadd_rn(acc[mt][nt][1], __fmul_rn((float)ci[1], __fmul_rn(ws0, xdv[nt][1])));
                    acc[mt][nt][2] = __fadd_rn(acc[mt][nt][2], __fmul_rn((float)ci[2], __fmul_rn(ws1, xdv[nt][0])));
                    acc[mt][nt][3] = __fadd_rn(acc[mt][nt][3], __fmul_rn((float)ci[3], __fmul_rn(ws1, xdv[nt][1])));
                }
            }
        }
    }

    #pragma unroll
    for (int mt = 0; mt < 2; mt++) {
        #pragma unroll
        for (int nt = 0; nt < 2; nt++) {
            int c0 = nt * 8 + 2 * tig;
            int r0 = mt * 16 + gid;
            P[warp][r0 + 0][c0 + 0] = acc[mt][nt][0];
            P[warp][r0 + 0][c0 + 1] = acc[mt][nt][1];
            P[warp][r0 + 8][c0 + 0] = acc[mt][nt][2];
            P[warp][r0 + 8][c0 + 1] = acc[mt][nt][3];
        }
    }
    __syncthreads();

    // Warp w reduces & quantizes column c = w (and c = w + 8 if n_cols > 8) in parallel!
    #pragma unroll
    for (int pass = 0; pass < 2; pass++) {
        int col = pass * 8 + warp;
        if (col < tl.n_cols) {
            float p04 = __fadd_rn(P[0][lane][col], P[4][lane][col]);
            float p26 = __fadd_rn(P[2][lane][col], P[6][lane][col]);
            float p15 = __fadd_rn(P[1][lane][col], P[5][lane][col]);
            float p37 = __fadd_rn(P[3][lane][col], P[7][lane][col]);
            float hval = nc_clamped_relu2_val(__fadd_rn(__fadd_rn(p04, p26), __fadd_rn(p15, p37)));
            // Quantize 32-element Q8 block in registers across the 32 lanes of this warp (0-ULP to nc_warp0_quant_q8_block!)
            float amax = fabsf(hval);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            float d  = __fdiv_rn(amax, 127.0f);
            float id = (d != 0.0f) ? __fdiv_rn(1.0f, d) : 0.0f;
            float sc = __fmul_rn(hval, id);
            int q = __float2int_rn(sc);
            if (q > 127)  q = 127;
            if (q < -127) q = -127;
            int32_t sq = q;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                sq += __shfl_xor_sync(0xffffffffu, sq, off);
            uint32_t qb = (uint32_t)(uint8_t)q;
            uint32_t p4 = qb
                        | (__shfl_down_sync(0xffffffffu, qb, 1) << 8)
                        | (__shfl_down_sync(0xffffffffu, qb, 2) << 16)
                        | (__shfl_down_sync(0xffffffffu, qb, 3) << 24);
            nc_q8_block_dev *dst_blk = &hot_hq_out[(size_t)(tl.task0 + col) * (size_t)n_qblks + (size_t)blockIdx.x];
            if ((lane & 3) == 0) ((uint32_t *)(dst_blk->qs))[lane >> 2] = p4;
            if (lane == 0) {
                dst_blk->d = d;
                dst_blk->sum_q = sq;
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(256) nc_mxfp4_team_tc_w2_exact(
    const unsigned char *w2_hot,
    const nc_q8_block_dev *hot_hq,
    const nc_hot_task_dev *tasks,
    const nc_hot_tile_dev *tiles,
    float *exp_out,
    int n_ff_exp,
    int moe_latent,
    int K_used,
    int n_tiles)
{
    int tile_id = (int)blockIdx.y;
    int row0    = (int)blockIdx.x * 32;
    if (row0 >= moe_latent || tile_id >= n_tiles) return;
    nc_hot_tile_dev tl = tiles[tile_id];
    if (tl.n_cols <= 0) return;

    __shared__ float P[8][32][17];
    const int tid  = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;

    const int n_blocks = n_ff_exp >> 5;
    const size_t row_bytes   = (size_t)n_blocks * 17u;
    const size_t slice_bytes = (size_t)moe_latent * row_bytes;
    const unsigned char *wslice = w2_hot + (size_t)tl.slot * slice_bytes;
    const int n_nt = (tl.n_cols > 8) ? 2 : 1;

    float acc[2][2][4];
    #pragma unroll
    for (int mt = 0; mt < 2; mt++)
        #pragma unroll
        for (int nt = 0; nt < 2; nt++)
            #pragma unroll
            for (int e = 0; e < 4; e++) acc[mt][nt][e] = 0.0f;

    for (int b = warp; b < n_blocks; b += 8) {
        unsigned bf[2][2];
        float xdv[2][2];
        #pragma unroll
        for (int nt = 0; nt < 2; nt++) {
            bf[nt][0] = 0u; bf[nt][1] = 0u;
            float xdg = 0.0f;
            if (nt < n_nt) {
                int col = nt * 8 + gid;
                if (col < tl.n_cols) {
                    const nc_q8_block_dev *xb = hot_hq + (size_t)(tl.task0 + col) * (size_t)n_blocks + (size_t)b;
                    const uint32_t *x32 = (const uint32_t *)(xb->qs);
                    bf[nt][0] = x32[tig];
                    bf[nt][1] = x32[4 + tig];
                    xdg = xb->d;
                }
            }
            xdv[nt][0] = __shfl_sync(0xffffffffu, xdg, (2 * tig) << 2);
            xdv[nt][1] = __shfl_sync(0xffffffffu, xdg, (2 * tig + 1) << 2);
        }

        #pragma unroll
        for (int mt = 0; mt < 2; mt++) {
            int r0 = row0 + mt * 16 + gid;
            int r1 = r0 + 8;
            bool v0 = (r0 < moe_latent), v1 = (r1 < moe_latent);
            const unsigned char *wb0 = wslice + (size_t)(v0 ? r0 : 0) * row_bytes + (size_t)b * 17u;
            const unsigned char *wb1 = wslice + (size_t)(v1 ? r1 : 0) * row_bytes + (size_t)b * 17u;
            float ws0 = v0 ? nc_e8m0_half_to_f32(wb0[0]) : 0.0f;
            float ws1 = v1 ? nc_e8m0_half_to_f32(wb1[0]) : 0.0f;
            uint32_t a0_b0 = v0 ? wb0[1 + 4 * tig + 0] : 0u, a0_b1 = v0 ? wb0[1 + 4 * tig + 1] : 0u;
            uint32_t a0_b2 = v0 ? wb0[1 + 4 * tig + 2] : 0u, a0_b3 = v0 ? wb0[1 + 4 * tig + 3] : 0u;
            uint32_t a1_b0 = v1 ? wb1[1 + 4 * tig + 0] : 0u, a1_b1 = v1 ? wb1[1 + 4 * tig + 1] : 0u;
            uint32_t a1_b2 = v1 ? wb1[1 + 4 * tig + 2] : 0u, a1_b3 = v1 ? wb1[1 + 4 * tig + 3] : 0u;
            unsigned af0 = nc_e2m1_s8_reg(a0_b0 & 0xFu) | (nc_e2m1_s8_reg(a0_b1 & 0xFu) << 8)
                         | (nc_e2m1_s8_reg(a0_b2 & 0xFu) << 16) | (nc_e2m1_s8_reg(a0_b3 & 0xFu) << 24);
            unsigned af2 = nc_e2m1_s8_reg(a0_b0 >> 4) | (nc_e2m1_s8_reg(a0_b1 >> 4) << 8)
                         | (nc_e2m1_s8_reg(a0_b2 >> 4) << 16) | (nc_e2m1_s8_reg(a0_b3 >> 4) << 24);
            unsigned af1 = nc_e2m1_s8_reg(a1_b0 & 0xFu) | (nc_e2m1_s8_reg(a1_b1 & 0xFu) << 8)
                         | (nc_e2m1_s8_reg(a1_b2 & 0xFu) << 16) | (nc_e2m1_s8_reg(a1_b3 & 0xFu) << 24);
            unsigned af3 = nc_e2m1_s8_reg(a1_b0 >> 4) | (nc_e2m1_s8_reg(a1_b1 >> 4) << 8)
                         | (nc_e2m1_s8_reg(a1_b2 >> 4) << 16) | (nc_e2m1_s8_reg(a1_b3 >> 4) << 24);

            #pragma unroll
            for (int nt = 0; nt < 2; nt++) {
                if (nt < n_nt) {
                    int ci[4] = { 0, 0, 0, 0 };
                    nc_i8_mma32(ci, af0, af1, af2, af3, bf[nt][0], bf[nt][1]);
                    acc[mt][nt][0] = __fadd_rn(acc[mt][nt][0], __fmul_rn((float)ci[0], __fmul_rn(ws0, xdv[nt][0])));
                    acc[mt][nt][1] = __fadd_rn(acc[mt][nt][1], __fmul_rn((float)ci[1], __fmul_rn(ws0, xdv[nt][1])));
                    acc[mt][nt][2] = __fadd_rn(acc[mt][nt][2], __fmul_rn((float)ci[2], __fmul_rn(ws1, xdv[nt][0])));
                    acc[mt][nt][3] = __fadd_rn(acc[mt][nt][3], __fmul_rn((float)ci[3], __fmul_rn(ws1, xdv[nt][1])));
                }
            }
        }
    }

    #pragma unroll
    for (int mt = 0; mt < 2; mt++) {
        #pragma unroll
        for (int nt = 0; nt < 2; nt++) {
            int c0 = nt * 8 + 2 * tig;
            int r0 = mt * 16 + gid;
            P[warp][r0 + 0][c0 + 0] = acc[mt][nt][0];
            P[warp][r0 + 0][c0 + 1] = acc[mt][nt][1];
            P[warp][r0 + 8][c0 + 0] = acc[mt][nt][2];
            P[warp][r0 + 8][c0 + 1] = acc[mt][nt][3];
        }
    }
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 2; pass++) {
        int col = pass * 8 + warp;
        int gr  = row0 + lane;
        if (col < tl.n_cols && gr < moe_latent) {
            float p04 = __fadd_rn(P[0][lane][col], P[4][lane][col]);
            float p26 = __fadd_rn(P[2][lane][col], P[6][lane][col]);
            float p15 = __fadd_rn(P[1][lane][col], P[5][lane][col]);
            float p37 = __fadd_rn(P[3][lane][col], P[7][lane][col]);
            float sum = __fadd_rn(__fadd_rn(p04, p26), __fadd_rn(p15, p37));
            nc_hot_task_dev tk = tasks[tl.task0 + col];
            size_t dst_idx = ((size_t)tk.tok_idx * (size_t)K_used + (size_t)tk.pick_k) * (size_t)moe_latent + (size_t)gr;
            exp_out[dst_idx] = sum;
        }
    }
}

#define NC_DEF_IQ3_TEAM_TC_EXACT(TAG, SBB, GRID_N, CONST_GRID, UNPACK_GRID_FN) \
extern "C" __global__ void __launch_bounds__(256) nc_##TAG##_team_tc_w1q8_exact( \
    const unsigned char *w1_hot, const nc_q8_block_dev *zq, const nc_hot_task_dev *tasks, \
    const nc_hot_tile_dev *tiles, nc_q8_block_dev *hot_hq_out, \
    int moe_latent, int n_ff_exp, int n_tiles) \
{ \
    int n_qblks = n_ff_exp >> 5; \
    int tile_id = (int)blockIdx.y; \
    if ((int)blockIdx.x >= n_qblks || tile_id >= n_tiles) return; \
    nc_hot_tile_dev tl = tiles[tile_id]; \
    if (tl.n_cols <= 0) return; \
    __shared__ uint32_t s_grid[GRID_N]; \
    __shared__ float P[8][32][17]; \
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3; \
    for (int gi = tid; gi < (GRID_N); gi += 256) s_grid[gi] = (CONST_GRID)[gi]; \
    __syncthreads(); \
    const int row0 = (int)blockIdx.x * 32, n_blocks = moe_latent >> 5; \
    const size_t row_bytes = (size_t)(moe_latent >> 8) * (size_t)(SBB), slice_bytes = (size_t)n_ff_exp * row_bytes; \
    const unsigned char *wslice = w1_hot + (size_t)tl.slot * slice_bytes; \
    const int n_nt = (tl.n_cols > 8) ? 2 : 1; \
    float acc[2][2][4]; \
    _Pragma("unroll") for (int mt = 0; mt < 2; mt++) _Pragma("unroll") for (int nt = 0; nt < 2; nt++) \
        _Pragma("unroll") for (int e = 0; e < 4; e++) acc[mt][nt][e] = 0.0f; \
    for (int b = warp; b < n_blocks; b += 8) { \
        unsigned bf[2][2]; float xdv[2][2]; \
        _Pragma("unroll") for (int nt = 0; nt < 2; nt++) { \
            bf[nt][0] = 0u; bf[nt][1] = 0u; float xdg = 0.0f; \
            if (nt < n_nt) { \
                int col = nt * 8 + gid; \
                if (col < tl.n_cols) { \
                    int tok = tasks[tl.task0 + col].tok_idx; \
                    const nc_q8_block_dev *xb = zq + (size_t)tok * (size_t)n_blocks + (size_t)b; \
                    const uint32_t *x32 = (const uint32_t *)(xb->qs); \
                    bf[nt][0] = x32[tig]; bf[nt][1] = x32[4 + tig]; xdg = xb->d; \
                } \
            } \
            xdv[nt][0] = __shfl_sync(0xffffffffu, xdg, (2 * tig) << 2); \
            xdv[nt][1] = __shfl_sync(0xffffffffu, xdg, (2 * tig + 1) << 2); \
        } \
        _Pragma("unroll") for (int mt = 0; mt < 2; mt++) { \
            int r0 = row0 + mt * 16 + gid, r1 = r0 + 8; \
            float ws0 = 0.0f, ws1 = 0.0f; int32_t w0s8[8], w1s8[8]; \
            UNPACK_GRID_FN(wslice + (size_t)r0 * row_bytes + (size_t)(b >> 3) * (size_t)(SBB), b & 7, s_grid, &ws0, w0s8); \
            UNPACK_GRID_FN(wslice + (size_t)r1 * row_bytes + (size_t)(b >> 3) * (size_t)(SBB), b & 7, s_grid, &ws1, w1s8); \
            unsigned af0 = (unsigned)w0s8[tig], af2 = (unsigned)w0s8[4 + tig]; \
            unsigned af1 = (unsigned)w1s8[tig], af3 = (unsigned)w1s8[4 + tig]; \
            _Pragma("unroll") for (int nt = 0; nt < 2; nt++) { \
                if (nt < n_nt) { \
                    int ci[4] = { 0, 0, 0, 0 }; \
                    nc_i8_mma32(ci, af0, af1, af2, af3, bf[nt][0], bf[nt][1]); \
                    acc[mt][nt][0] = __fadd_rn(acc[mt][nt][0], __fmul_rn((float)ci[0], __fmul_rn(ws0, xdv[nt][0]))); \
                    acc[mt][nt][1] = __fadd_rn(acc[mt][nt][1], __fmul_rn((float)ci[1], __fmul_rn(ws0, xdv[nt][1]))); \
                    acc[mt][nt][2] = __fadd_rn(acc[mt][nt][2], __fmul_rn((float)ci[2], __fmul_rn(ws1, xdv[nt][0]))); \
                    acc[mt][nt][3] = __fadd_rn(acc[mt][nt][3], __fmul_rn((float)ci[3], __fmul_rn(ws1, xdv[nt][1]))); \
                } \
            } \
        } \
    } \
    _Pragma("unroll") for (int mt = 0; mt < 2; mt++) _Pragma("unroll") for (int nt = 0; nt < 2; nt++) { \
        int c0 = nt * 8 + 2 * tig, r0 = mt * 16 + gid; \
        P[warp][r0 + 0][c0 + 0] = acc[mt][nt][0]; P[warp][r0 + 0][c0 + 1] = acc[mt][nt][1]; \
        P[warp][r0 + 8][c0 + 0] = acc[mt][nt][2]; P[warp][r0 + 8][c0 + 1] = acc[mt][nt][3]; \
    } \
    __syncthreads(); \
    _Pragma("unroll") for (int pass = 0; pass < 2; pass++) { \
        int col = pass * 8 + warp; \
        if (col < tl.n_cols) { \
            float p04 = __fadd_rn(P[0][lane][col], P[4][lane][col]); \
            float p26 = __fadd_rn(P[2][lane][col], P[6][lane][col]); \
            float p15 = __fadd_rn(P[1][lane][col], P[5][lane][col]); \
            float p37 = __fadd_rn(P[3][lane][col], P[7][lane][col]); \
            float hval = nc_clamped_relu2_val(__fadd_rn(__fadd_rn(p04, p26), __fadd_rn(p15, p37))); \
            float amax = fabsf(hval); \
            _Pragma("unroll") for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off)); \
            float d = __fdiv_rn(amax, 127.0f), id = (d != 0.0f) ? __fdiv_rn(1.0f, d) : 0.0f; \
            int q = __float2int_rn(__fmul_rn(hval, id)); \
            if (q > 127) q = 127; \
            if (q < -127) q = -127; \
            int32_t sq = q; \
            _Pragma("unroll") for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off); \
            uint32_t qb = (uint32_t)(uint8_t)q; \
            uint32_t p4 = qb | (__shfl_down_sync(0xffffffffu, qb, 1) << 8) | (__shfl_down_sync(0xffffffffu, qb, 2) << 16) | (__shfl_down_sync(0xffffffffu, qb, 3) << 24); \
            nc_q8_block_dev *dst_blk = &hot_hq_out[(size_t)(tl.task0 + col) * (size_t)n_qblks + (size_t)blockIdx.x]; \
            if ((lane & 3) == 0) ((uint32_t *)(dst_blk->qs))[lane >> 2] = p4; \
            if (lane == 0) { dst_blk->d = d; dst_blk->sum_q = sq; } \
        } \
    } \
} \
extern "C" __global__ void __launch_bounds__(256) nc_##TAG##_team_tc_w2_exact( \
    const unsigned char *w2_hot, const nc_q8_block_dev *hot_hq, const nc_hot_task_dev *tasks, \
    const nc_hot_tile_dev *tiles, float *exp_out, int n_ff_exp, int moe_latent, int K_used, int n_tiles) \
{ \
    int tile_id = (int)blockIdx.y, row0 = (int)blockIdx.x * 32; \
    if (row0 >= moe_latent || tile_id >= n_tiles) return; \
    nc_hot_tile_dev tl = tiles[tile_id]; \
    if (tl.n_cols <= 0) return; \
    __shared__ uint32_t s_grid[GRID_N]; \
    __shared__ float P[8][32][17]; \
    const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, gid = lane >> 2, tig = lane & 3; \
    for (int gi = tid; gi < (GRID_N); gi += 256) s_grid[gi] = (CONST_GRID)[gi]; \
    __syncthreads(); \
    const int n_blocks = n_ff_exp >> 5; \
    const size_t row_bytes = (size_t)(n_ff_exp >> 8) * (size_t)(SBB), slice_bytes = (size_t)moe_latent * row_bytes; \
    const unsigned char *wslice = w2_hot + (size_t)tl.slot * slice_bytes; \
    const int n_nt = (tl.n_cols > 8) ? 2 : 1; \
    float acc[2][2][4]; \
    _Pragma("unroll") for (int mt = 0; mt < 2; mt++) _Pragma("unroll") for (int nt = 0; nt < 2; nt++) \
        _Pragma("unroll") for (int e = 0; e < 4; e++) acc[mt][nt][e] = 0.0f; \
    for (int b = warp; b < n_blocks; b += 8) { \
        unsigned bf[2][2]; float xdv[2][2]; \
        _Pragma("unroll") for (int nt = 0; nt < 2; nt++) { \
            bf[nt][0] = 0u; bf[nt][1] = 0u; float xdg = 0.0f; \
            if (nt < n_nt) { \
                int col = nt * 8 + gid; \
                if (col < tl.n_cols) { \
                    const nc_q8_block_dev *xb = hot_hq + (size_t)(tl.task0 + col) * (size_t)n_blocks + (size_t)b; \
                    const uint32_t *x32 = (const uint32_t *)(xb->qs); \
                    bf[nt][0] = x32[tig]; bf[nt][1] = x32[4 + tig]; xdg = xb->d; \
                } \
            } \
            xdv[nt][0] = __shfl_sync(0xffffffffu, xdg, (2 * tig) << 2); \
            xdv[nt][1] = __shfl_sync(0xffffffffu, xdg, (2 * tig + 1) << 2); \
        } \
        _Pragma("unroll") for (int mt = 0; mt < 2; mt++) { \
            int r0 = row0 + mt * 16 + gid, r1 = r0 + 8; \
            bool v0 = (r0 < moe_latent), v1 = (r1 < moe_latent); \
            float ws0 = 0.0f, ws1 = 0.0f; int32_t w0s8[8] = {0}, w1s8[8] = {0}; \
            if (v0) UNPACK_GRID_FN(wslice + (size_t)r0 * row_bytes + (size_t)(b >> 3) * (size_t)(SBB), b & 7, s_grid, &ws0, w0s8); \
            if (v1) UNPACK_GRID_FN(wslice + (size_t)r1 * row_bytes + (size_t)(b >> 3) * (size_t)(SBB), b & 7, s_grid, &ws1, w1s8); \
            unsigned af0 = (unsigned)w0s8[tig], af2 = (unsigned)w0s8[4 + tig]; \
            unsigned af1 = (unsigned)w1s8[tig], af3 = (unsigned)w1s8[4 + tig]; \
            _Pragma("unroll") for (int nt = 0; nt < 2; nt++) { \
                if (nt < n_nt) { \
                    int ci[4] = { 0, 0, 0, 0 }; \
                    nc_i8_mma32(ci, af0, af1, af2, af3, bf[nt][0], bf[nt][1]); \
                    acc[mt][nt][0] = __fadd_rn(acc[mt][nt][0], __fmul_rn((float)ci[0], __fmul_rn(ws0, xdv[nt][0]))); \
                    acc[mt][nt][1] = __fadd_rn(acc[mt][nt][1], __fmul_rn((float)ci[1], __fmul_rn(ws0, xdv[nt][1]))); \
                    acc[mt][nt][2] = __fadd_rn(acc[mt][nt][2], __fmul_rn((float)ci[2], __fmul_rn(ws1, xdv[nt][0]))); \
                    acc[mt][nt][3] = __fadd_rn(acc[mt][nt][3], __fmul_rn((float)ci[3], __fmul_rn(ws1, xdv[nt][1]))); \
                } \
            } \
        } \
    } \
    _Pragma("unroll") for (int mt = 0; mt < 2; mt++) _Pragma("unroll") for (int nt = 0; nt < 2; nt++) { \
        int c0 = nt * 8 + 2 * tig, r0 = mt * 16 + gid; \
        P[warp][r0 + 0][c0 + 0] = acc[mt][nt][0]; P[warp][r0 + 0][c0 + 1] = acc[mt][nt][1]; \
        P[warp][r0 + 8][c0 + 0] = acc[mt][nt][2]; P[warp][r0 + 8][c0 + 1] = acc[mt][nt][3]; \
    } \
    __syncthreads(); \
    _Pragma("unroll") for (int pass = 0; pass < 2; pass++) { \
        int col = pass * 8 + warp, gr = row0 + lane; \
        if (col < tl.n_cols && gr < moe_latent) { \
            float p04 = __fadd_rn(P[0][lane][col], P[4][lane][col]); \
            float p26 = __fadd_rn(P[2][lane][col], P[6][lane][col]); \
            float p15 = __fadd_rn(P[1][lane][col], P[5][lane][col]); \
            float p37 = __fadd_rn(P[3][lane][col], P[7][lane][col]); \
            float sum = __fadd_rn(__fadd_rn(p04, p26), __fadd_rn(p15, p37)); \
            nc_hot_task_dev tk = tasks[tl.task0 + col]; \
            size_t dst_idx = ((size_t)tk.tok_idx * (size_t)K_used + (size_t)tk.pick_k) * (size_t)moe_latent + (size_t)gr; \
            exp_out[dst_idx] = sum; \
        } \
    } \
}

NC_DEF_IQ3_TEAM_TC_EXACT(iq3_xxs, 98u,  256, c_nc_iq3xxs_grid, nc_iq3xxs_unpack32_s8_grid)
NC_DEF_IQ3_TEAM_TC_EXACT(iq3_s,   110u, 512, c_nc_iq3s_grid,   nc_iq3s_unpack32_s8_grid)
#undef NC_DEF_IQ3_TEAM_TC_EXACT

// -----------------------------------------------------------------------------
// 13. Frontier Wave B: 0-ULP Zero-Sync Sparse-MQA VRAM Hot-Slot Demand Paging
// -----------------------------------------------------------------------------
extern "C" __global__ void nc_mqa_cell_forget(int32_t *place, int32_t *owner, int32_t *used,
                                              int pos, int T, int n_ctx, int cap_slots) {
    int idx = pos + (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int step = (int)(gridDim.x * blockDim.x);
    int hi = pos + T;
    if (hi > n_ctx) hi = n_ctx;
    for (int tau = idx; tau < hi; tau += step) {
        if (tau < 0) continue;
        int s = place[tau];
        if (s >= 0 && s < cap_slots) {
            place[tau] = -1;
            owner[s] = -1;
            used[s] = 0;
        }
    }
}

extern "C" __global__ void nc_mqa_cell_mark(const int32_t *sel_keys, const uint8_t *chunk_in_vram,
                                            int t_sp0, int T, int idx_topk, int chunk_shift, int n_ctx,
                                            int32_t *place, int32_t *used, int32_t *meta,
                                            int32_t *miss, int cap_slots) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = (T - t_sp0) * idx_topk;
    if (i >= total) return;
    int tau = sel_keys[(size_t)t_sp0 * (size_t)idx_topk + (size_t)i];
    if (tau < 0 || tau >= n_ctx) return;
    if (chunk_in_vram && chunk_in_vram[tau >> chunk_shift] != 0) return;
    int round = meta[0] + 1;
    int old = atomicCAS(&place[tau], -1, -2);
    if (old >= 0) {
        used[old] = round;
    } else if (old == -1) {
        int m = atomicAdd(&meta[1], 1);
        if (m < cap_slots) miss[m] = tau;
        else place[tau] = -1;
    }
}

extern "C" __global__ void nc_mqa_cell_room(const int32_t *used, int32_t *meta,
                                            int32_t *room, int cap_slots) {
    if (meta[1] == 0) return;
    int s = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (s >= cap_slots) return;
    int round = meta[0] + 1;
    int u = used[s];
    if (u == round) return;
    if (u < round - 1) {
        int i = atomicAdd(&meta[2], 1);
        room[i] = s;
    } else {
        int i = atomicAdd(&meta[3], 1);
        room[cap_slots - 1 - i] = s;
    }
}

extern "C" __global__ void nc_mqa_cell_fill(unsigned char *hot_k, unsigned char *hot_v, float *hot_sc,
                                            const unsigned long long *chunk_bases,
                                            unsigned long long layer_off,
                                            unsigned long long k_layer_b,
                                            unsigned long long v_layer_b,
                                            int head_dim, int chunk_shift, int n_ctx, int cap_slots,
                                            int32_t *place, int32_t *owner, int32_t *used,
                                            const int32_t *meta, const int32_t *room, const int32_t *miss) {
    __shared__ int sh_s, sh_tau;
    const int tid = (int)threadIdx.x;
    int n_miss = meta[1];
    if (n_miss > cap_slots) n_miss = cap_slots;
    const int cmask = (1 << chunk_shift) - 1;
    for (int m = (int)blockIdx.x; m < n_miss; m += (int)gridDim.x) {
        if (tid == 0) {
            const int n_old = meta[2], n_rec = meta[3];
            const int tau = miss[m];
            const int s = (m < n_old) ? room[m]
                        : ((m - n_old < n_rec) ? room[cap_slots - 1 - (m - n_old)] : -1);
            sh_tau = tau;
            sh_s = s;
            if (s >= 0) {
                int prev = owner[s];
                if (prev >= 0 && prev < n_ctx) place[prev] = -1;
                owner[s] = tau;
                used[s] = meta[0] + 1;
                place[tau] = s;
            } else if (tau >= 0 && tau < n_ctx) {
                place[tau] = -1;
            }
        }
        __syncthreads();
        if (sh_s >= 0) {
            int cid = sh_tau >> chunk_shift;
            size_t crow = (size_t)(sh_tau & cmask);
            const unsigned char *cbase = (const unsigned char *)(uintptr_t)chunk_bases[cid] + (size_t)layer_off;
            const unsigned char *sk = cbase + crow * (size_t)head_dim;
            const unsigned char *sv = cbase + (size_t)k_layer_b + crow * (size_t)head_dim;
            const float *ssc        = (const float *)(cbase + (size_t)k_layer_b + (size_t)v_layer_b) + crow * 4u;
            unsigned char *dk = hot_k + (size_t)sh_s * (size_t)head_dim;
            unsigned char *dv = hot_v + (size_t)sh_s * (size_t)head_dim;
            float *dsc        = hot_sc + (size_t)sh_s * 4u;
            if ((head_dim & 3) == 0) {
                int nw = head_dim >> 2;
                if (tid < nw) ((uint32_t *)dk)[tid] = ((const uint32_t *)sk)[tid];
                else if (tid < 2 * nw) ((uint32_t *)dv)[tid - nw] = ((const uint32_t *)sv)[tid - nw];
                else if (tid < 2 * nw + 4) dsc[tid - 2 * nw] = ssc[tid - 2 * nw];
            } else {
                for (int d = tid; d < head_dim; d += (int)blockDim.x) {
                    dk[d] = sk[d];
                    dv[d] = sv[d];
                }
                if (tid < 4) dsc[tid] = ssc[tid];
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void nc_mqa_cell_swap(int32_t *sel_keys, const int32_t *place,
                                            int t_sp0, int T, int idx_topk, int n_ctx) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = (T - t_sp0) * idx_topk;
    if (i >= total) return;
    size_t off = (size_t)t_sp0 * (size_t)idx_topk + (size_t)i;
    int tau = sel_keys[off];
    if (tau < 0 || tau >= n_ctx) return;
    int s = place[tau];
    if (s >= 0) sel_keys[off] = n_ctx + s;
}

extern "C" __global__ void nc_mqa_cell_next(int32_t *used, int32_t *meta, int cap_slots) {
    int round = meta[0];
    if (round >= 0x3fffffff) {
        int s = (int)(blockIdx.x * blockDim.x + threadIdx.x);
        if (s < cap_slots) used[s] = (used[s] >= round) ? 1 : 0;
        __syncthreads();
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            meta[0] = 1; meta[1] = 0; meta[2] = 0; meta[3] = 0;
        }
        return;
    }
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        meta[0] = round + 1;
        meta[1] = 0;
        meta[2] = 0;
        meta[3] = 0;
    }
}

extern "C" __global__ void nc_mqa_sparse_attn_paged_hot(
    const float *q_in,
    const unsigned long long *chunk_bases,
    unsigned long long layer_off,
    unsigned long long k_layer_b,
    unsigned long long v_layer_b,
    const unsigned char *hot_k,
    const unsigned char *hot_v,
    const float *hot_sc,
    const int32_t *sel_keys,
    float *attn_out,
    int n_head,
    int head_dim,
    int idx_topk,
    int chunk_shift,
    int n_ctx,
    int pos,
    int T)
{
    extern __shared__ float sm_scores[];
    __shared__ float sm_wmax[8];
    __shared__ float sm_gmax;
    __shared__ float sm_inv_sum;

    int h    = (int)blockIdx.x;
    int t    = (int)blockIdx.y;
    int tid  = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    if (h >= n_head || t >= T) return;

    int seq_len    = pos + t + 1;
    bool is_sparse = (seq_len > idx_topk);
    int n_keys     = is_sparse ? idx_topk : seq_len;
    int gw         = head_dim < 128 ? head_dim : 128;
    int cmask      = (1 << chunk_shift) - 1;
    float scale    = __fdiv_rn(1.0f, __fsqrt_rn((float)head_dim));

    const float *qh = q_in + ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)head_dim;
    const int32_t *tkeys = sel_keys + (size_t)t * (size_t)idx_topk;

    float local_max = -1e38f;
    for (int i = warp; i < n_keys; i += 8) {
        int raw = is_sparse ? tkeys[i] : i;
        const unsigned char *kt;
        const float *ksc;
        if (raw >= n_ctx) {
            size_t hs = (size_t)(raw - n_ctx);
            kt  = hot_k + hs * (size_t)head_dim;
            ksc = hot_sc + hs * 4u;
        } else {
            int cid = raw >> chunk_shift;
            size_t crow = (size_t)(raw & cmask);
            const unsigned char *cbase = (const unsigned char *)(uintptr_t)chunk_bases[cid] + (size_t)layer_off;
            kt  = cbase + crow * (size_t)head_dim;
            ksc = (const float *)(cbase + (size_t)k_layer_b + (size_t)v_layer_b) + crow * 4u;
        }
        float ks0 = ksc[0], ks1 = ksc[1];
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            float kv = __fmul_rn(nc_e4m3fn_to_f32(kt[d]), (d >= gw) ? ks1 : ks0);
            dot = __fadd_rn(dot, __fmul_rn(qh[d], kv));
        }
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 16));
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 8));
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 4));
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 2));
        dot = __fadd_rn(dot, __shfl_down_sync(0xffffffffu, dot, 1));
        if (lane == 0) {
            float sc = __fmul_rn(dot, scale);
            sm_scores[i] = sc;
            if (sc > local_max) local_max = sc;
        }
    }
    if (lane == 0) sm_wmax[warp] = local_max;
    __syncthreads();

    if (tid == 0) {
        float gm = sm_wmax[0];
        for (int w = 1; w < 8; w++) if (sm_wmax[w] > gm) gm = sm_wmax[w];
        sm_gmax = gm;
    }
    __syncthreads();

    float gm = sm_gmax;
    for (int i = tid; i < n_keys; i += 256)
        sm_scores[i] = nc_p_expf(__fsub_rn(sm_scores[i], gm));
    __syncthreads();

    if (tid == 0) {
        double zsum = 0.0;
        for (int i = 0; i < n_keys; i++) zsum = __dadd_rn(zsum, (double)sm_scores[i]);
        sm_inv_sum = __fdiv_rn(1.0f, __double2float_rn(zsum));
    }
    __syncthreads();

    float inv_z = sm_inv_sum;
    float *odst = attn_out + ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)head_dim;
    for (int d = tid; d < head_dim; d += 256) {
        int vg = (d >= gw) ? 3 : 2;
        float acc = 0.0f;
        for (int i = 0; i < n_keys; i++) {
            int raw = is_sparse ? tkeys[i] : i;
            const unsigned char *vt;
            float vs;
            if (raw >= n_ctx) {
                size_t hs = (size_t)(raw - n_ctx);
                vt = hot_v + hs * (size_t)head_dim;
                vs = hot_sc[hs * 4u + (size_t)vg];
            } else {
                int cid = raw >> chunk_shift;
                size_t crow = (size_t)(raw & cmask);
                const unsigned char *cbase = (const unsigned char *)(uintptr_t)chunk_bases[cid] + (size_t)layer_off;
                const float *ksc = (const float *)(cbase + (size_t)k_layer_b + (size_t)v_layer_b) + crow * 4u;
                vs = ksc[vg];
                vt = cbase + (size_t)k_layer_b + crow * (size_t)head_dim;
            }
            float vv = __fmul_rn(nc_e4m3fn_to_f32(vt[d]), vs);
            acc = __fadd_rn(acc, __fmul_rn(sm_scores[i], vv));
        }
        odst[d] = __fmul_rn(acc, inv_z);
    }
}

extern "C" __global__ void nc_mqa_sparse_attn_fast_paged_hot(
    const float *q_in,
    const unsigned long long *chunk_bases,
    unsigned long long layer_off,
    unsigned long long k_layer_b,
    unsigned long long v_layer_b,
    const unsigned char *hot_k,
    const unsigned char *hot_v,
    const float *hot_sc,
    const int32_t *sel_keys,
    float *attn_out,
    int n_head,
    int head_dim,
    int idx_topk,
    int chunk_shift,
    int n_ctx,
    int pos,
    int T)
{
    extern __shared__ float sm_scores[];
    __shared__ float sm_wmax[8];
    __shared__ float sm_wsum[8];
    __shared__ float sm_gmax;
    __shared__ float sm_inv_sum;

    int h    = (int)blockIdx.x;
    int t    = (int)blockIdx.y;
    int tid  = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    if (h >= n_head || t >= T) return;

    int seq_len    = pos + t + 1;
    bool is_sparse = (seq_len > idx_topk);
    int n_keys     = is_sparse ? idx_topk : seq_len;
    int gw         = head_dim < 128 ? head_dim : 128;
    int cmask      = (1 << chunk_shift) - 1;
    float scale    = rsqrtf((float)head_dim);

    const float *qh = q_in + ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)head_dim;
    const int32_t *tkeys = sel_keys + (size_t)t * (size_t)idx_topk;

    float local_max = -1e38f;
    for (int i = warp; i < n_keys; i += 8) {
        int raw = is_sparse ? tkeys[i] : i;
        const unsigned char *kt;
        const float *ksc;
        if (raw >= n_ctx) {
            size_t hs = (size_t)(raw - n_ctx);
            kt  = hot_k + hs * (size_t)head_dim;
            ksc = hot_sc + hs * 4u;
        } else {
            int cid = raw >> chunk_shift;
            size_t crow = (size_t)(raw & cmask);
            const unsigned char *cbase = (const unsigned char *)(uintptr_t)chunk_bases[cid] + (size_t)layer_off;
            kt  = cbase + crow * (size_t)head_dim;
            ksc = (const float *)(cbase + (size_t)k_layer_b + (size_t)v_layer_b) + crow * 4u;
        }
        float ks0 = ksc[0], ks1 = ksc[1];
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            float kv = nc_e4m3fn_to_f32(kt[d]) * ((d >= gw) ? ks1 : ks0);
            dot += qh[d] * kv;
        }
        for (int off = 16; off > 0; off >>= 1)
            dot += __shfl_down_sync(0xffffffffu, dot, off);
        if (lane == 0) {
            float sc = dot * scale;
            sm_scores[i] = sc;
            if (sc > local_max) local_max = sc;
        }
    }
    if (lane == 0) sm_wmax[warp] = local_max;
    __syncthreads();

    if (warp == 0) {
        float gm = (lane < 8) ? sm_wmax[lane] : -1e38f;
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 4));
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 2));
        gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, 1));
        if (lane == 0) sm_gmax = gm;
    }
    __syncthreads();

    float gm = sm_gmax;
    float psum = 0.0f;
    for (int i = tid; i < n_keys; i += 256) {
        float p = nc_fast_expf(sm_scores[i] - gm);
        sm_scores[i] = p;
        psum += p;
    }
    for (int off = 16; off > 0; off >>= 1)
        psum += __shfl_xor_sync(0xffffffffu, psum, off);
    if (lane == 0) sm_wsum[warp] = psum;
    __syncthreads();

    if (warp == 0) {
        float zs = (lane < 8) ? sm_wsum[lane] : 0.0f;
        zs += __shfl_xor_sync(0xffffffffu, zs, 4);
        zs += __shfl_xor_sync(0xffffffffu, zs, 2);
        zs += __shfl_xor_sync(0xffffffffu, zs, 1);
        if (lane == 0) sm_inv_sum = 1.0f / zs;
    }
    __syncthreads();

    float inv_z = sm_inv_sum;
    float *odst = attn_out + ((size_t)t * (size_t)n_head + (size_t)h) * (size_t)head_dim;
    if (head_dim <= 128) {
        __shared__ float sm_vhalf[128];
        int d = tid & 127;
        int half = tid >> 7;
        float acc = 0.0f;
        if (d < head_dim) {
            int vg = (d >= gw) ? 3 : 2;
            for (int i = half; i < n_keys; i += 2) {
                int raw = is_sparse ? tkeys[i] : i;
                const unsigned char *vt;
                float vs;
                if (raw >= n_ctx) {
                    size_t hs = (size_t)(raw - n_ctx);
                    vt = hot_v + hs * (size_t)head_dim;
                    vs = hot_sc[hs * 4u + (size_t)vg];
                } else {
                    int cid = raw >> chunk_shift;
                    size_t crow = (size_t)(raw & cmask);
                    const unsigned char *cbase = (const unsigned char *)(uintptr_t)chunk_bases[cid] + (size_t)layer_off;
                    const float *ksc = (const float *)(cbase + (size_t)k_layer_b + (size_t)v_layer_b) + crow * 4u;
                    vs = ksc[vg];
                    vt = cbase + (size_t)k_layer_b + crow * (size_t)head_dim;
                }
                acc += sm_scores[i] * (nc_e4m3fn_to_f32(vt[d]) * vs);
            }
            if (half == 1) sm_vhalf[d] = acc;
        }
        __syncthreads();
        if (half == 0 && d < head_dim)
            odst[d] = (acc + sm_vhalf[d]) * inv_z;
    } else {
        for (int d = tid; d < head_dim; d += 256) {
            int vg = (d >= gw) ? 3 : 2;
            float acc = 0.0f;
            for (int i = 0; i < n_keys; i++) {
                int raw = is_sparse ? tkeys[i] : i;
                const unsigned char *vt;
                float vs;
                if (raw >= n_ctx) {
                    size_t hs = (size_t)(raw - n_ctx);
                    vt = hot_v + hs * (size_t)head_dim;
                    vs = hot_sc[hs * 4u + (size_t)vg];
                } else {
                    int cid = raw >> chunk_shift;
                    size_t crow = (size_t)(raw & cmask);
                    const unsigned char *cbase = (const unsigned char *)(uintptr_t)chunk_bases[cid] + (size_t)layer_off;
                    const float *ksc = (const float *)(cbase + (size_t)k_layer_b + (size_t)v_layer_b) + crow * 4u;
                    vs = ksc[vg];
                    vt = cbase + (size_t)k_layer_b + crow * (size_t)head_dim;
                }
                acc += sm_scores[i] * (nc_e4m3fn_to_f32(vt[d]) * vs);
            }
            odst[d] = acc * inv_z;
        }
    }
}

// -----------------------------------------------------------------------------
// 14. Cross-Architecture Study Ports:
//     - Lossless 12-bit chunked rANS cold-capsule plane decoder (1-plane & 2-plane MXFP4)
//     - Cooperative sX[16][33] bank-conflict-free shared-memory multi-row quantized matvec
// -----------------------------------------------------------------------------
extern "C" __global__ void nc_rans_decode_plane(
    const unsigned char *pbuf,
    uint32_t pay_avail,
    uint32_t raw_len,
    uint32_t n_chunks,
    int scatter_mode,
    unsigned char *dst,
    uint32_t *err_flag)
{
    __shared__ uint16_t s_freq[256];
    __shared__ uint16_t s_cum[256];
    __shared__ uint8_t  s_lut[4096];
    __shared__ uint32_t s_bad;

    int tid = (int)threadIdx.x;
    for (int s = tid; s < 256; s += (int)blockDim.x)
        s_freq[s] = nc_u16_le(pbuf + (size_t)s * 2u);
    __syncthreads();

    if (tid == 0) {
        uint32_t sum = 0;
        uint32_t bad = 0;
        for (int s = 0; s < 256; s++) {
            s_cum[s] = (uint16_t)sum;
            uint32_t fs = (uint32_t)s_freq[s];
            if (sum + fs > 4096u) bad = 1u;
            sum += fs;
        }
        if (sum != 4096u) bad = 1u;
        if (nc_u32_le(pbuf + 512u) != n_chunks || nc_u32_le(pbuf + 516u) != raw_len)
            bad = 1u;
        s_bad = bad;
        if (bad) atomicOr(err_flag, 1u);
    }
    __syncthreads();
    if (s_bad) return;

    for (int s = tid; s < 256; s += (int)blockDim.x) {
        uint32_t c0 = s_cum[s];
        uint32_t fs = s_freq[s];
        for (uint32_t k = 0; k < fs && (c0 + k) < 4096u; k++)
            s_lut[c0 + k] = (uint8_t)s;
    }
    __syncthreads();

    uint32_t chunk_id = (uint32_t)(blockIdx.x * blockDim.x + threadIdx.x);
    if (chunk_id >= n_chunks) return;

    const unsigned char *coff_ptr = pbuf + 520u;
    uint32_t o0 = nc_u32_le(coff_ptr + (size_t)chunk_id * 4u);
    uint32_t o1 = nc_u32_le(coff_ptr + (size_t)(chunk_id + 1u) * 4u);
    if (o1 < o0 || (o1 - o0) < 4u || o1 > pay_avail) {
        atomicOr(err_flag, 1u);
        return;
    }

    size_t hdr_b = 520u + 4u * ((size_t)n_chunks + 1u);
    const unsigned char *p    = pbuf + hdr_b + o0;
    const unsigned char *pend = pbuf + hdr_b + o1;
    uint32_t x = nc_u32_le(p);
    p += 4u;

    size_t s0 = (size_t)chunk_id << 12;
    size_t clen = (s0 + 4096u <= (size_t)raw_len) ? 4096u : ((size_t)raw_len - s0);

    for (size_t i = 0; i < clen; i++) {
        uint32_t slot = x & 4095u;
        uint8_t sym = s_lut[slot];
        x = (uint32_t)s_freq[sym] * (x >> 12) + slot - (uint32_t)s_cum[sym];
        while (x < (1u << 23) && p < pend) x = (x << 8) | (uint32_t)(*p++);
        size_t idx = s0 + i;
        if (scatter_mode == 0) {
            dst[idx] = sym;
        } else if (scatter_mode == 1) {
            dst[idx * 17u] = sym;
        } else {
            dst[(idx >> 4) * 17u + 1u + (idx & 15u)] = sym;
        }
    }
    if (p != pend || x != (1u << 23))
        atomicOr(err_flag, 1u);
}

static __device__ __constant__ float c_nc_mxfp4_kvalues[16] = {
    0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
};

extern "C" __global__ void __launch_bounds__(128) nc_matvec_sX_tiled(
    const unsigned char *W,
    int wtype,
    const float *X,
    int x_stride,
    float *Y,
    int y_stride,
    int n_in,
    int n_out,
    int T,
    float beta_dst)
{
    __shared__ float sX[16][33]; // +1 padding eliminates 32-way shared-memory bank conflicts across rows

    int tid     = (int)threadIdx.x;
    int warp_id = tid >> 5;
    int lane    = tid & 31;
    int row     = (int)blockIdx.x * 4 + warp_id;
    bool valid  = (row < n_out);

    float acc[16];
    int Teff = T <= 16 ? T : 16;
    if (Teff <= 0) return;
    int n_load = Teff << 5;
    for (int t = 0; t < Teff; t++) acc[t] = 0.0f;

    if (wtype == 0) { // T_F32
        const float *wr = valid ? ((const float *)W + (size_t)row * (size_t)n_in) : NULL;
        for (int col0 = 0; col0 < n_in; col0 += 32) {
            for (int idx = tid; idx < n_load; idx += 128) {
                int tt = idx >> 5, cc = idx & 31;
                sX[tt][cc] = (col0 + cc < n_in)
                           ? __ldg(&X[(size_t)tt * (size_t)x_stride + (size_t)(col0 + cc)])
                           : 0.0f;
            }
            __syncthreads();
            if (valid && (col0 + lane) < n_in) {
                float w = __ldg(&wr[col0 + lane]);
                for (int t = 0; t < Teff; t++) acc[t] = __fadd_rn(acc[t], __fmul_rn(w, sX[t][lane]));
            }
            __syncthreads();
        }
    } else if (wtype == 30) { // T_BF16
        const uint16_t *wr = valid ? ((const uint16_t *)W + (size_t)row * (size_t)n_in) : NULL;
        for (int col0 = 0; col0 < n_in; col0 += 32) {
            for (int idx = tid; idx < n_load; idx += 128) {
                int tt = idx >> 5, cc = idx & 31;
                sX[tt][cc] = (col0 + cc < n_in)
                           ? __ldg(&X[(size_t)tt * (size_t)x_stride + (size_t)(col0 + cc)])
                           : 0.0f;
            }
            __syncthreads();
            if (valid && (col0 + lane) < n_in) {
                float w = nc_bf16_to_f32(__ldg(&wr[col0 + lane]));
                for (int t = 0; t < Teff; t++) acc[t] = __fadd_rn(acc[t], __fmul_rn(w, sX[t][lane]));
            }
            __syncthreads();
        }
    } else if (wtype == 8) { // T_Q8_0 (34 B / 32)
        int nb = n_in >> 5;
        const unsigned char *wr = valid ? (W + (size_t)row * (size_t)nb * 34u) : NULL;
        for (int b = 0; b < nb; b++) {
            int col0 = b << 5;
            for (int idx = tid; idx < n_load; idx += 128)
                sX[idx >> 5][idx & 31] = __ldg(&X[(size_t)(idx >> 5) * (size_t)x_stride + (size_t)(col0 + (idx & 31))]);
            __syncthreads();
            if (valid) {
                const unsigned char *blk = wr + (size_t)b * 34u;
                float d = nc_f16_to_f32(nc_u16_le(blk));
                float w = __fmul_rn(d, (float)((int8_t)__ldg(&blk[2 + lane])));
                for (int t = 0; t < Teff; t++) acc[t] = __fadd_rn(acc[t], __fmul_rn(w, sX[t][lane]));
            }
            __syncthreads();
        }
    } else if (wtype == 39) { // T_MXFP4 (17 B / 32, half-split [0..15 | 16..31])
        int nb = n_in >> 5;
        const unsigned char *wr = valid ? (W + (size_t)row * (size_t)nb * 17u) : NULL;
        for (int b = 0; b < nb; b++) {
            int col0 = b << 5;
            for (int idx = tid; idx < n_load; idx += 128)
                sX[idx >> 5][idx & 31] = __ldg(&X[(size_t)(idx >> 5) * (size_t)x_stride + (size_t)(col0 + (idx & 31))]);
            __syncthreads();
            if (valid) {
                const unsigned char *blk = wr + (size_t)b * 17u;
                float d = nc_e8m0_half_to_f32(__ldg(&blk[0]));
                uint8_t qb = __ldg(&blk[1 + (lane & 15)]);
                uint8_t nib = (lane < 16) ? (qb & 0xFu) : (qb >> 4);
                float w = __fmul_rn(c_nc_mxfp4_kvalues[nib], d);
                for (int t = 0; t < Teff; t++) acc[t] = __fadd_rn(acc[t], __fmul_rn(w, sX[t][lane]));
            }
            __syncthreads();
        }
    } else if (wtype == 11) { // T_Q3_K (110 B / 256: hmask[32], qs[64], scales[12], d[2])
        int nsb = n_in >> 8;
        const unsigned char *wr = valid ? (W + (size_t)row * (size_t)nsb * 110u) : NULL;
        for (int sb = 0; sb < nsb; sb++) {
            const unsigned char *blk = valid ? (wr + (size_t)sb * 110u) : NULL;
            float d_all = valid ? nc_f16_to_f32(nc_u16_le(blk + 108u)) : 0.0f;
            const unsigned char *hm = valid ? blk : NULL;
            const unsigned char *qs = valid ? (blk + 32u) : NULL;
            const unsigned char *sc = valid ? (blk + 96u) : NULL;
            for (int sub = 0; sub < 8; sub++) {
                int col0 = (sb << 8) + (sub << 5);
                for (int idx = tid; idx < n_load; idx += 128)
                    sX[idx >> 5][idx & 31] = __ldg(&X[(size_t)(idx >> 5) * (size_t)x_stride + (size_t)(col0 + (idx & 31))]);
                __syncthreads();
                if (valid) {
                    int is = (sub << 1) + (lane >> 4);
                    uint8_t sc_lo = (is < 8) ? (sc[is] & 0x0Fu) : (uint8_t)((sc[is - 8] >> 4) & 0x0Fu);
                    uint8_t sc_hi = (uint8_t)((sc[8 + (is & 3)] >> (2 * (is >> 2))) & 0x03u);
                    int scale_i = (int)(sc_lo | (uint8_t)(sc_hi << 4)) - 32;
                    int q_off = (sub >> 2) * 32 + lane;
                    int shift = (sub & 3) * 2;
                    int q2 = (__ldg(&qs[q_off]) >> shift) & 3;
                    int hbit = (__ldg(&hm[lane]) >> sub) & 1;
                    int qv = q2 - (hbit ? 0 : 4);
                    float w = __fmul_rn(__fmul_rn(d_all, (float)scale_i), (float)qv);
                    for (int t = 0; t < Teff; t++) acc[t] = __fadd_rn(acc[t], __fmul_rn(w, sX[t][lane]));
                }
                __syncthreads();
            }
        }
    }

    if (valid) {
        for (int t = 0; t < Teff; t++) {
            float v = acc[t];
            v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, 16));
            v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, 8));
            v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, 4));
            v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, 2));
            v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, 1));
            if (lane == 0) {
                float *dst = &Y[(size_t)t * (size_t)y_stride + (size_t)row];
                *dst = (beta_dst != 0.0f) ? __fadd_rn(__fmul_rn(beta_dst, *dst), v) : v;
            }
        }
    }
}
