// The Qwen4 route's DeltaNet heads on Metal in the CPU's own order (kernels_ink2.metal k_dn_recur_cpu, the precise
// opt-in) where a float32 subnormal decides a result. The device flushes subnormal operands and results to zero; the
// CPU keeps them. A state value the decay drives below 2^-126 is still the CPU's addend in the update fma, and when
// delta * k falls exactly midway between two floats that subnormal breaks the tie: the CPU rounds toward it, a
// flushed zero rounds to even (two rows of a real Qwen4 run, one bit each). Checked here: those two rows against the
// CPU's own bytes, and constructed ties broken by a positive and a negative subnormal, a zero (ties to even, which the
// device always gave), and a subnormal state read back in. The host's reference is this file's plain IEEE arithmetic
// (no fast math, no contraction; fmaf the fused operation) in the CPU build's order, and it must reproduce both real
// rows before its own cases count.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "metal_library.h"
#include "test_stdout.h"

// P0: the state row before the step, the head's k and the CPU's row after it;
// v 0x3d1c4cf8, beta 0x3f7f81f0, decay 0x0783d39a
static const uint32_t P0_ST[128] = {
    0xbb40d68fu, 0x3b5f5664u, 0x3b65e380u, 0xbc407ed8u, 0x3c014639u, 0x3b434840u, 0xbc4d2730u, 0x3a61dbd3u,
    0xbb80c89du, 0x39c66302u, 0xba9792e4u, 0x385f2eedu, 0xbb237856u, 0xb9590189u, 0xbb80b65du, 0xbb7b0021u,
    0x3b48c75du, 0x3a313749u, 0xbc198534u, 0x3b7b2998u, 0x37dc4700u, 0xbb8038eeu, 0xbc458cb6u, 0xba9f24f6u,
    0x3985b848u, 0xbb966610u, 0xb9abf218u, 0x3a5a8f74u, 0xb7d9b1a9u, 0x39dcbabeu, 0xbb3d4c46u, 0x3a8bb80du,
    0x3beecb9du, 0x3b4b379du, 0x3c1bbde7u, 0x3a652448u, 0xbabfbd9fu, 0x3a5264beu, 0x3a52cf30u, 0x3b8a7c0bu,
    0x3c50f1d2u, 0x394edcf2u, 0xbbc128f5u, 0xbaa32bd8u, 0x39489cabu, 0xbab0917au, 0x39908f7fu, 0xbbe9bb59u,
    0xba8c610cu, 0x3b8101e2u, 0x3b0532a7u, 0x3b2795a8u, 0xbb9d9f61u, 0x3a988292u, 0xba47f910u, 0x3b8f44eau,
    0x3b6fa92eu, 0xb90472a8u, 0x3940b4a8u, 0xbb85d89cu, 0xbaba8680u, 0x3a2125bdu, 0xba5c700fu, 0xbb5a2243u,
    0x39b4f270u, 0xb9919befu, 0xb804eaadu, 0xbc4d721eu, 0x3bdcfdc6u, 0x3b5b6a8au, 0x3a3bd7e6u, 0xba8d1af3u,
    0x3aab1b58u, 0x39e71407u, 0xbb37cb70u, 0xbb27e4d2u, 0x3a5df1fdu, 0x3a5a9676u, 0x390f4324u, 0xba502045u,
    0xbb1a8363u, 0x396da0f8u, 0x3bf04b25u, 0x383b3ac1u, 0xbbc1c3e1u, 0x3b13090du, 0xb9c17d13u, 0x3a071007u,
    0xbaecef8bu, 0x3ab442e4u, 0xbb02c53du, 0xbb02f29cu, 0xbc095067u, 0xbc636ac5u, 0x3b5291c6u, 0x3b5db59du,
    0x3ab60e41u, 0xba941721u, 0xbb64611au, 0x3a9ac0fau, 0x3a81e327u, 0xbb77d8a0u, 0x3ad16534u, 0xbb12c1a6u,
    0x3a007822u, 0xb60e7f77u, 0xbba70a3cu, 0x3b72d54cu, 0x3c43506du, 0xbaf9adb2u, 0xba1c19c4u, 0xb9aaeaa5u,
    0xba27faafu, 0x39af70d1u, 0x39e812e3u, 0x3a607f7eu, 0xbb2d5c4au, 0xbbe13c96u, 0xba9e2143u, 0xbc0046bdu,
    0xbc20a16eu, 0xbbab21e9u, 0xbaee6ca9u, 0xbad9c9f9u, 0xba250a7eu, 0xba505793u, 0x3b48f485u, 0xbb5f7267u,
};
static const uint32_t P0_K[128] = {
    0xbdde3082u, 0xbbcbbc8au, 0x3d84b651u, 0xbe6be313u, 0x3e1ceb94u, 0x3c8a8d1au, 0xbe80ff3du, 0x3d8abd71u,
    0xbb92795fu, 0xbcd3ce1bu, 0x3c82186eu, 0xbca61d2cu, 0x3cec2688u, 0xbd8bdae4u, 0xbd9d816au, 0xbccfe36cu,
    0x3d1e84f2u, 0xbd12dad8u, 0xbe2cb131u, 0xbcb44e5fu, 0xbdc9ed26u, 0xbcc55f3bu, 0xbe752b11u, 0xbbb43dd0u,
    0xbb060d47u, 0xbd96c1fau, 0xbcb7e325u, 0x3da9cfecu, 0x3a1d9894u, 0x3caaa620u, 0xbcd9d2f2u, 0xbcbc2714u,
    0x3ecbbe63u, 0x3ca52b95u, 0x3e2d1f1eu, 0x3d03fa40u, 0x3be6e2ccu, 0x3cdec5b0u, 0x3dfe9530u, 0xbdfb2742u,
    0x3e2b9f21u, 0xbb854d02u, 0xbd7a091au, 0x3d11a508u, 0x3d5f7e78u, 0xbc98ab91u, 0xbd065167u, 0xbe87c206u,
    0x3d09eff8u, 0xbc0d53c7u, 0x3d5f0d6fu, 0xbda0e5f0u, 0xbdd47219u, 0x3c95b712u, 0xbdcf459au, 0xbc25fb00u,
    0xbd0d69e6u, 0x3c53f0c2u, 0x39ee8bcbu, 0xbd1f3aa2u, 0xbceb394fu, 0xbc219a51u, 0x3c305ffeu, 0xbd924c52u,
    0xbd4878a0u, 0xbccb16c0u, 0xbb17aff3u, 0xbe81ff8au, 0x3be4cf4cu, 0xbd077cc0u, 0x3d188088u, 0x3b72e3b3u,
    0x3d8a834bu, 0x3d38d832u, 0xbd778a66u, 0x3c975c86u, 0xbbbc8af5u, 0xbd51aa06u, 0x3c9dd126u, 0xbccaaa90u,
    0xbd516c77u, 0xbbe960bfu, 0x3d3b9802u, 0x3dc3bf70u, 0xbda0a32du, 0x3c1797f4u, 0x3be5f85fu, 0xbc818e6fu,
    0xbcfaddb6u, 0x3d8d7d04u, 0xbd01ebb9u, 0x3c098d4au, 0xbe0d55c4u, 0xbe8a4dd3u, 0xbd285715u, 0xbb4d8ab1u,
    0xbb85300fu, 0xbca30167u, 0xbc96d464u, 0xbbbe0d84u, 0xbd1134a6u, 0x3c8e99bau, 0x3d6cc7f6u, 0x3cf76163u,
    0xbcdb09e1u, 0xb87e8e16u, 0xbdeff5a6u, 0x3d81345bu, 0x3e2b3b1eu, 0x3c9317ecu, 0xbb0ea080u, 0xbb5f4a83u,
    0xbd2822d1u, 0xbcb6e2f0u, 0xbc93113au, 0xbcd4f2eau, 0xbd81fa7du, 0xbbed9e5bu, 0x3d3bd338u, 0xbe017f0cu,
    0xbe4164d7u, 0xbdf0a079u, 0x3d28952fu, 0xbaa6a636u, 0x3d0b2c62u, 0x3d4ba174u, 0x3d6b0ccbu, 0xbd24b1acu,
};
static const uint32_t P0_CPU[128] = {
    0xbb87658fu, 0xb9784dc8u, 0x3b21be33u, 0xbc0fbe60u, 0x3bbf3f1cu, 0x3a28dbf8u, 0xbc1d3712u, 0x3b2916e2u,
    0xb93283ecu, 0xba811198u, 0x3a1e8dc6u, 0xba4a738eu, 0x3a8fe77bu, 0xbb2a72c6u, 0xbb3ff5b9u, 0xba7d5d2cu,
    0x3ac13207u, 0xbab2fab7u, 0xbbd277f4u, 0xba5bbf84u, 0xbb761906u, 0xba708c10u, 0xbc15663eu, 0xb95bab56u,
    0xb8a3602fu, 0xbb37bc69u, 0xba601cd5u, 0x3b4ef568u, 0x37c011f4u, 0x3a4ffa77u, 0xba84bc8bu, 0xba654fa0u,
    0x3c785009u, 0x3a494d1eu, 0x3bd2fdedu, 0x3aa0d8feu, 0x398cb234u, 0x3a87c077u, 0x3b9b22e9u, 0xbb990becu,
    0x3bd129f0u, 0xb92275dau, 0xbb185d8cu, 0x3ab18122u, 0x3b083111u, 0xba3a1119u, 0xbaa3b336u, 0xbc257477u,
    0x3aa81c76u, 0xb9ac3e1bu, 0x3b07ec30u, 0xbb44183cu, 0xbb817587u, 0x3a36771eu, 0xbb7c9cd4u, 0xb9ca49e8u,
    0xbaac5910u, 0x3a0126b6u, 0x37915d30u, 0xbac20f75u, 0xba8f56ecu, 0xb9c4f413u, 0x39d6f4feu, 0xbb324d04u,
    0xbaf45303u, 0xba7783bau, 0xb8b8de70u, 0xbc1e6f70u, 0x398b6e52u, 0xbaa5200au, 0x3ab9dca6u, 0x391402c1u,
    0x3b28d003u, 0x3ae1477du, 0xbb16d856u, 0x3a3878c3u, 0xb965c95bu, 0xbaff8737u, 0x3a4056e6u, 0xba76ffe0u,
    0xbaff3c31u, 0xb98e36f4u, 0x3ae4a142u, 0x3b6e9151u, 0xbb43c6dfu, 0x39b8c131u, 0x398c235au, 0xba1de597u,
    0xba98df1bu, 0x3b2c705du, 0xba9e5749u, 0x39a7a432u, 0xbbac4087u, 0xbc288ed9u, 0xbacd2a22u, 0xb8fa8108u,
    0xb9225292u, 0xba46a9b6u, 0xba37d2dau, 0xb967a079u, 0xbab0f82au, 0x3a2dcb5bu, 0x3b1049dau, 0x3a96bf58u,
    0xba857a05u, 0xb61b1e95u, 0xbb9239b1u, 0x3b1d77cfu, 0x3bd0b00du, 0x3a334528u, 0xb8add39cu, 0xb9081168u,
    0xbaccea6fu, 0xba5ee494u, 0xba333cffu, 0xba81c407u, 0xbb1e6948u, 0xb990cc7fu, 0x3ae4e96cu, 0xbb9dd2d7u,
    0xbbebb2e6u, 0xbb92a1cau, 0x3acd75d1u, 0xb84b1a92u, 0x3aa99e17u, 0x3af82cc5u, 0x3b0f3bccu, 0xbac8b88au,
};
static const uint32_t P0_VBD[3] = { 0x3d1c4cf8u, 0x3f7f81f0u, 0x0783d39au };

// P1: the state row before the step, the head's k and the CPU's row after it;
// v 0xbb8ae5a5, beta 0x3f7aa914, decay 0x061f2160
static const uint32_t P1_ST[128] = {
    0x3afed984u, 0x3a68000au, 0xb9d75c9bu, 0xb96f021fu, 0xba46625eu, 0x39db4ae3u, 0x39637fffu, 0xba5c0961u,
    0xb9c7914fu, 0xb78faa5fu, 0xba782e4au, 0x39f98652u, 0xba7dbdddu, 0x395b4e7fu, 0x372e826cu, 0xb95432f5u,
    0x3b10b47cu, 0xba6ae3a2u, 0xb984acb2u, 0xb9b17a3bu, 0xba9fd338u, 0x39e7ede9u, 0x3a7e712au, 0x3a1b60ecu,
    0xba9bf869u, 0xb9681c79u, 0x3a2748e2u, 0x3a9e1843u, 0xb946c3f6u, 0xb8bd7939u, 0xba996283u, 0x39fe1823u,
    0x39ad0ad9u, 0xb914f0aau, 0xba49b579u, 0x3914d432u, 0x3bce952cu, 0x3883d116u, 0x39d12bceu, 0xb98c62e8u,
    0x3901f9bfu, 0xba0aca1eu, 0x3ba5f4e4u, 0xba4281f1u, 0x3a772908u, 0xba2bac68u, 0xba2e6d2eu, 0x39874906u,
    0xba296b19u, 0xb8a5eefau, 0x396aecbcu, 0x3abb7d31u, 0xb9a8e4e4u, 0xba163860u, 0x3a2badadu, 0x39d5447bu,
    0xb951f96fu, 0xb9b3cc85u, 0x39eb7bdcu, 0x3951f41eu, 0x3a84a124u, 0xba0c8820u, 0x39c9c4ccu, 0xb7c9a958u,
    0x38a0fff4u, 0xba9e6eb6u, 0xba16305cu, 0x3a5146ffu, 0x3a90ac40u, 0x3809d135u, 0x3a166cf4u, 0xb9bf8937u,
    0x3ad29aceu, 0x39c51609u, 0x3bab23f2u, 0xb9180acau, 0x391110ccu, 0x3a22e2a4u, 0xba2bc00du, 0x3ad0c24fu,
    0xb9f1ccbeu, 0x39f58c28u, 0xba472aa2u, 0xbaa13b19u, 0xba5f6111u, 0x39d91d90u, 0xb93591d9u, 0xba979c50u,
    0x3a116beau, 0xba4bc63du, 0xba0c21efu, 0x3a1ff99au, 0xb9990facu, 0x3a693222u, 0xb89d4022u, 0xb9bcb756u,
    0x39f64b90u, 0x3a897302u, 0x3b092aabu, 0xbaafc24au, 0x39a5b1bfu, 0x390bbcbbu, 0x3a5da93bu, 0xba61c768u,
    0x3999123eu, 0xb9a65392u, 0x38d59129u, 0xbb01c1fdu, 0x3bdb0d39u, 0xbab63213u, 0x38d0408fu, 0x3a69f191u,
    0x3a0d2b91u, 0xb9a46fc0u, 0x3a2f924fu, 0xba66fb76u, 0xbabf1703u, 0xba0e59ceu, 0x39bda727u, 0xba8de8f2u,
    0x3aae5159u, 0xba3c81d8u, 0xb9ac36a4u, 0x39c17ce6u, 0x39e403a2u, 0xba14eb60u, 0xba60e783u, 0xba5a46fcu,
};
static const uint32_t P1_K[128] = {
    0x3e211cd1u, 0x3d3b13a0u, 0xbd2e7b71u, 0xbd4e9227u, 0x3dee5330u, 0x3dcc1e8fu, 0xbdb07428u, 0x3d597572u,
    0x3a4dbd15u, 0x3cf24cf6u, 0xbd755ec7u, 0x3c47ec88u, 0xbdac5439u, 0x3d4ea651u, 0xb9e41de2u, 0x3dcf410au,
    0x3d3beb3au, 0xbca741abu, 0xbcee64b3u, 0xbd66331bu, 0xbda27b93u, 0x3d93f4c5u, 0x3caab097u, 0xbd7ea1adu,
    0x3d145ff4u, 0x39319c9bu, 0x3d9f8e10u, 0x3dccc09fu, 0x3ced5c86u, 0xba94ebafu, 0xbd873e7au, 0xbd5c7265u,
    0x3b2d7cc2u, 0xbcc56a3cu, 0xbdaf5aa9u, 0x3d057a7cu, 0x3ea500b6u, 0xbdb5dabeu, 0x3d05ea11u, 0xbae42a2bu,
    0x3be8d91cu, 0x3c8e018eu, 0x3e260eb9u, 0x3bce8515u, 0x3ddf043au, 0xbb4bd445u, 0xbde78d24u, 0xbd49d693u,
    0xba093267u, 0xbcb5b760u, 0x3bb2bce9u, 0xbd7c67e1u, 0x3caabc50u, 0xbc2703fau, 0xba09f682u, 0xbd8d6414u,
    0x3d21a690u, 0xbc9457fau, 0x3da3a4bdu, 0x3d3d0503u, 0x3dc4c30cu, 0xbd910cf5u, 0x3dcad6d5u, 0xbd523769u,
    0x3cb3570bu, 0xbd691b45u, 0x3abf3d2eu, 0x3c36529fu, 0x3d8277f8u, 0x3d94480eu, 0xbdacf13au, 0xbcb8830bu,
    0x3b951d0fu, 0x3bf4236fu, 0x3e4a4ca8u, 0xbd759d5au, 0xbd9b78aeu, 0x3d8372e6u, 0xbdba6cc9u, 0x3de92e35u,
    0x3dd4bb4au, 0x3c733e3du, 0xbd449973u, 0x3cd8508au, 0xbda58771u, 0xbe038ff9u, 0xbd944dddu, 0x3cfa34c1u,
    0x3d1cbc65u, 0x3da6aee8u, 0xbd29bf0au, 0x3da1f059u, 0xbbc6db2au, 0x3d99dad5u, 0xbcd854dfu, 0xbd0b469fu,
    0xbd1112b8u, 0x3d1ffeb8u, 0x3b4d1a6au, 0xbd8edc31u, 0x3de87841u, 0x3d3b8c23u, 0x3dd80079u, 0x3dc0bdf9u,
    0xbd98cae4u, 0x3d150f6cu, 0xbd286ed3u, 0x3db02df7u, 0xbca2abefu, 0x3db55ebbu, 0x3e012e70u, 0xbbc8f742u,
    0xbb76506eu, 0x3d1692c6u, 0xbc06678au, 0xbda6aa8du, 0xbdf7f00au, 0xbe07e3c4u, 0x3d21b415u, 0xbd2cf9f2u,
    0x3f0cf5b6u, 0xbdc8025bu, 0x3e19c362u, 0x3e00b78bu, 0xbc685303u, 0x3cbdd0e4u, 0xbbf8e576u, 0xbcdf1c90u,
};
static const uint32_t P1_CPU[128] = {
    0xba2b2e9eu, 0xb946c4dau, 0x39396328u, 0x395b7b49u, 0xb9fd3863u, 0xb9d8e078u, 0x39bb7b6bu, 0xb9670cc9u,
    0xb65a98e6u, 0xb900b8e3u, 0x39825a5au, 0xb8546b50u, 0x39b7197du, 0xb95b90b6u, 0x35f25fc0u, 0xb9dc351bu,
    0xb947a9eeu, 0x38b1b5c6u, 0x38fd4afeu, 0x3974964du, 0x39aca34cu, 0xb99d3411u, 0xb8b55ba0u, 0x398745e4u,
    0xb91da5f3u, 0xb53cb665u, 0xb9a986f1u, 0xb9d98ca9u, 0xb8fc324eu, 0x369e3a6au, 0x398fb262u, 0x396a398bu,
    0xb738548eu, 0x38d1c0e0u, 0x39ba5054u, 0xb90dd224u, 0xbaaf50c1u, 0x39c1386au, 0xb90e48b2u, 0x36f26cceu,
    0xb7f766aeu, 0xb896e1a7u, 0xba306fa5u, 0xb7db6d66u, 0xb9ecf47eu, 0x37589189u, 0x39f605f6u, 0x395673fcu,
    0x3611c58du, 0x38c112d6u, 0xb7bde8b8u, 0x39861730u, 0xb8b56815u, 0x3831743au, 0x361295eau, 0x39963a55u,
    0xb92bc0f9u, 0x389d9d7au, 0xb9addf09u, 0xb948d553u, 0xb9d10f3du, 0x399a1dc4u, 0xb9d78442u, 0x395f5ae0u,
    0xb8be8c7cu, 0x3977acf9u, 0xb6cb3101u, 0xb841b7c9u, 0xb98a9f77u, 0xb99d8c8fu, 0x39b7c04eu, 0x38c40b3cu,
    0xb79e6ee0u, 0xb801b2d3u, 0xba56f172u, 0x39827b98u, 0x39a53039u, 0xb98baa14u, 0x39c61396u, 0xb9f7c118u,
    0xb9e206ffu, 0xb8813910u, 0x3950e30au, 0xb8e5d593u, 0x39afdfe8u, 0x3a0bc8f9u, 0x399d92bbu, 0xb904ec07u,
    0xb926882bu, 0xb9b119d7u, 0x39345afbu, 0xb9ac0f5fu, 0x37d348ddu, 0xb9a37882u, 0x38e5da2du, 0x3913fb09u,
    0x391a23e4u, 0xb929fea3u, 0xb759ec11u, 0x3997c9f4u, 0xb9f6ffc5u, 0xb94744e5u, 0xb9e58081u, 0xb9ccc9d9u,
    0x39a25792u, 0xb91e6063u, 0x3932f5c0u, 0xb9bb30d6u, 0x38acd6aeu, 0xb9c0b4a7u, 0xba094157u, 0x37d586b6u,
    0x3782dabau, 0xb91ffbf2u, 0x380ece03u, 0x39b11536u, 0x3a03b785u, 0x3a106200u, 0xb92bcf56u, 0x3937c991u,
    0xbb15c511u, 0x39d48281u, 0xba235f98u, 0xba08c304u, 0x3876d833u, 0xb8c9adf2u, 0x380439e7u, 0x38ed0e59u,
};
static const uint32_t P1_VBD[3] = { 0xbb8ae5a5u, 0x3f7aa914u, 0x061f2160u };

typedef struct { int32_t n, cd, sk, ng, nh, hv, kd, inner; float rcp; } dn_cpu_args;   // kernels_ink2.metal's

static int failures;
static float bf(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint32_t fb(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

// the CPU build's dot (kernels_ink2.metal dn_cpu_dot's description), in IEEE
static float ref_dot(const float *a, const float *b, int n) {
    int i = 0;
    float s = 0.0f;
    if (n > 3) {
        if (n >= 16) {
            float c[4][4] = { { 0 } };
            for (; i + 16 <= n; i += 16)
                for (int g = 0; g < 4; g++)
                    for (int l = 0; l < 4; l++) c[g][l] = fmaf(a[i + 4 * g + l], b[i + 4 * g + l], c[g][l]);
            float t[4];
            for (int l = 0; l < 4; l++) t[l] = (c[3][l] + c[2][l]) + (c[1][l] + c[0][l]);
            s = (t[0] + t[1]) + (t[2] + t[3]);
        }
        const int n4 = n & ~3;
        if (i < n4) {
            float v[4] = { s, 0.0f, 0.0f, 0.0f };
            for (; i + 4 <= n4; i += 4)
                for (int l = 0; l < 4; l++) v[l] = fmaf(a[i + l], b[i + l], v[l]);
            s = (v[0] + v[1]) + (v[2] + v[3]);
        }
    }
    for (; i < n; i++) s = fmaf(a[i], b[i], s);
    return s;
}

// one value row's step: the decay, pred, delta and the fused update; its output y = st . q times 1/sqrtf(hv)
static float ref_row(float *st, const float *k, const float *q, int hv, float v, float beta, float decay) {
    for (int i = 0; i < hv; i++) st[i] = st[i] * decay;
    const float pred = ref_dot(st, k, hv);
    const float delta = (v - pred) * beta;
    for (int i = 0; i < hv; i++) st[i] = fmaf(delta, k[i], st[i]);
    return ref_dot(st, q, hv) * (1.0f / sqrtf((float)hv));
}

// the device's step for one head, one token, the row under test as row 0 (every other row zero)
static float dev_row(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLComputePipelineState> p, float *st,
                     const float *k, const float *qv, int hv, float v, float beta, float decay) {
    const int cd = 3 * hv;   // q, k (one group of hv) and v (one head of hv)
    float *cv = calloc((size_t)cd, sizeof(float)), *state = calloc((size_t)hv * hv, sizeof(float));
    if (qv) memcpy(cv, qv, sizeof(float) * (size_t)hv);
    memcpy(cv + hv, k, sizeof(float) * (size_t)hv);
    cv[2 * hv] = v;
    memcpy(state, st, sizeof(float) * (size_t)hv);
    id<MTLBuffer> bcv = [dev newBufferWithBytes:cv length:sizeof(float) * cd options:MTLResourceStorageModeShared];
    id<MTLBuffer> bb = [dev newBufferWithBytes:&beta length:sizeof beta options:MTLResourceStorageModeShared];
    id<MTLBuffer> bd = [dev newBufferWithBytes:&decay length:sizeof decay options:MTLResourceStorageModeShared];
    id<MTLBuffer> bs = [dev newBufferWithBytes:state length:sizeof(float) * (size_t)hv * hv
                                       options:MTLResourceStorageModeShared];
    id<MTLBuffer> by = [dev newBufferWithLength:sizeof(float) * (size_t)hv options:MTLResourceStorageModeShared];
    const dn_cpu_args a = { 1, cd, hv, 1, 1, hv, hv, hv, 1.0f / sqrtf((float)hv) };
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:p];
    [ce setBuffer:bcv offset:0 atIndex:0];
    [ce setBuffer:bb offset:0 atIndex:1];
    [ce setBuffer:bd offset:0 atIndex:2];
    [ce setBuffer:bs offset:0 atIndex:3];
    [ce setBuffer:by offset:0 atIndex:4];
    [ce setBytes:&a length:sizeof a atIndex:5];
    [ce dispatchThreads:MTLSizeMake((NSUInteger)hv, 1, 1) threadsPerThreadgroup:MTLSizeMake((NSUInteger)hv, 1, 1)];
    [ce endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(st, bs.contents, sizeof(float) * (size_t)hv);
    const float y0 = ((const float *)by.contents)[0];
    free(cv);
    free(state);
    return y0;
}

static void expect_row(const char *what, const float *got, const float *want, int hv) {
    int bad = 0;
    for (int i = 0; i < hv; i++)
        if (fb(got[i]) != fb(want[i])) {
            if (!bad) fprintf(stderr, "FAIL: %s: element %d is 0x%08x, the CPU's 0x%08x\n", what, i, fb(got[i]),
                              fb(want[i]));
            bad++;
        }
    if (bad) failures++;
    else printf("ok: %s\n", what);
}

static void probe(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLComputePipelineState> p, const char *what,
                  const uint32_t *stb, const uint32_t *kb, const uint32_t *cpub, const uint32_t *vbd) {
    float st[128], k[128], want[128], ref[128], got[128];
    for (int i = 0; i < 128; i++) { st[i] = bf(stb[i]); k[i] = bf(kb[i]); want[i] = bf(cpub[i]); }
    memcpy(ref, st, sizeof st);
    ref_row(ref, k, k, 128, bf(vbd[0]), bf(vbd[1]), bf(vbd[2]));
    char line[160];
    snprintf(line, sizeof line, "%s: the host's reference reproduces the CPU's row", what);
    expect_row(line, ref, want, 128);
    memcpy(got, st, sizeof st);
    dev_row(dev, q, p, got, k, NULL, 128, bf(vbd[0]), bf(vbd[1]), bf(vbd[2]));
    snprintf(line, sizeof line, "%s: the device's row is the CPU's", what);
    expect_row(line, got, want, 128);
}

// a tie at element 3: delta = 1.5 (v 1.5, beta 1, pred a subnormal or zero that 1.5 absorbs) and k[3] just above 1,
// so delta * k[3] falls exactly midway between two floats and st[3] after the decay breaks the tie. With k[3] =
// 1 + 2^-23 the even neighbour is the upper one (only a negative breaker rounds differently from even); with
// 1 + 3 * 2^-23 it is the lower one (only a positive breaker does)
#define K_EVEN_UP   0x3f800001u
#define K_EVEN_DOWN 0x3f800003u
static void step(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLComputePipelineState> p, const char *what, int hv,
                 float st3, float decay, uint32_t k3, float v, float beta) {
    float st[128] = { 0 }, k[128] = { 0 }, qv[128] = { 0 }, ref[128], got[128];
    st[3] = st3;
    k[3] = bf(k3);
    qv[3] = 1.0f;   // y reads element 3 too
    memcpy(ref, st, sizeof st);
    const float yr = ref_row(ref, k, qv, hv, v, beta, decay);
    memcpy(got, st, sizeof st);
    const float yd = dev_row(dev, q, p, got, k, qv, hv, v, beta, decay);
    expect_row(what, got, ref, hv);
    if (fb(yd) != fb(yr)) {
        fprintf(stderr, "FAIL: %s: its output is 0x%08x, the CPU's 0x%08x\n", what, fb(yd), fb(yr));
        failures++;
    }
}
static void tie(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLComputePipelineState> p, const char *what, int hv,
                float st3, float decay, uint32_t k3) {
    step(dev, q, p, what, hv, st3, decay, k3, 1.5f, 1.0f);
}

int main(void) {
    test_stdout_by_line();
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            printf("metal dn subnormal: skipped (no Metal device)\n");
            return 0;
        }
        char why[512] = "";
        id<MTLLibrary> lib = ink2_library(dev, false, why, sizeof why);
        if (!lib) {
            fprintf(stderr, "FAIL: the Inkling library does not compile: %s\n", why);
            return 1;
        }
        id<MTLFunction> fn = [lib newFunctionWithName:@"k_dn_recur_cpu"];
        NSError *err = nil;
        id<MTLComputePipelineState> p = fn ? [dev newComputePipelineStateWithFunction:fn error:&err] : nil;
        if (!p) {
            fprintf(stderr, "FAIL: no k_dn_recur_cpu pipeline\n");
            return 1;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        probe(dev, q, p, "Qwen4 run, head 16 element 83 (a positive subnormal breaks the tie)", P0_ST, P0_K, P0_CPU,
              P0_VBD);
        probe(dev, q, p, "Qwen4 run, head 18 element 6 (a negative tie broken by a subnormal)", P1_ST, P1_K, P1_CPU,
              P1_VBD);
        const float s100 = ldexpf(1.0f, -100), d30 = ldexpf(1.0f, -30);   // their product 2^-130, subnormal
        for (int w = 0; w < 2; w++) {
            const int hv = w ? 20 : 16;   // the dot's sixteen-wide body alone, and with a four-wide remainder
            char line[128];
            snprintf(line, sizeof line, "hv %d: a positive subnormal from the decay rounds the tie up", hv);
            tie(dev, q, p, line, hv, s100, d30, K_EVEN_DOWN);
            snprintf(line, sizeof line, "hv %d: a negative subnormal from the decay rounds the tie down", hv);
            tie(dev, q, p, line, hv, -s100, d30, K_EVEN_UP);
            for (int e = 0; e < 2; e++) {
                snprintf(line, sizeof line, "hv %d: a zero leaves the tie to even (even neighbour %s)", hv,
                         e ? "below" : "above");
                tie(dev, q, p, line, hv, 0.0f, d30, e ? K_EVEN_DOWN : K_EVEN_UP);
                snprintf(line, sizeof line, "hv %d: a negative zero leaves the tie to even (even neighbour %s)", hv,
                         e ? "below" : "above");
                tie(dev, q, p, line, hv, -0.0f, d30, e ? K_EVEN_DOWN : K_EVEN_UP);
            }
            snprintf(line, sizeof line, "hv %d: a positive subnormal state read back in rounds the tie up", hv);
            tie(dev, q, p, line, hv, ldexpf(1.0f, -130), 1.0f, K_EVEN_DOWN);
            snprintf(line, sizeof line, "hv %d: a negative subnormal state read back in rounds the tie down", hv);
            tie(dev, q, p, line, hv, -ldexpf(1.0f, -130), 1.0f, K_EVEN_UP);
            // v 0: pred itself is the subnormal (the dot's guarded lanes and sums), delta = -pred, and the update,
            // the state and the output y all carry it
            snprintf(line, sizeof line, "hv %d: a subnormal pred makes delta, the state and y (positive)", hv);
            step(dev, q, p, line, hv, s100, d30, K_EVEN_UP, 0.0f, 1.0f);
            snprintf(line, sizeof line, "hv %d: a subnormal pred makes delta, the state and y (negative)", hv);
            step(dev, q, p, line, hv, -s100, d30, K_EVEN_UP, 0.0f, 1.0f);
            // beta 1/2: delta is half of -pred, so the state keeps about 2^-131 and y = st . q * 1/sqrt(hv) is a
            // subnormal product too
            snprintf(line, sizeof line, "hv %d: a subnormal state leaves a subnormal output y (positive)", hv);
            step(dev, q, p, line, hv, s100, d30, K_EVEN_UP, 0.0f, 0.5f);
            snprintf(line, sizeof line, "hv %d: a subnormal state leaves a subnormal output y (negative)", hv);
            step(dev, q, p, line, hv, -s100, d30, K_EVEN_UP, 0.0f, 0.5f);
        }
    }
    printf(failures ? "metal dn subnormal: %d checks failed\n" : "metal dn subnormal: all checks passed\n", failures);
    return failures ? 1 : 0;
}
