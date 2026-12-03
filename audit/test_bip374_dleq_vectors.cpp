// ============================================================================
// BIP-374 DLEQ proofs -- official vectors + negative fixtures (CAAS module)
// ============================================================================
//
// Module id: bip374_dleq_vectors (section standard_vectors, advisory=false,
// CPU-only). Built only with SECP256K1_BUILD_ZK.
//
// OFFICIAL VECTORS (embedded verbatim, every row):
//   Source : https://github.com/bitcoin/bips
//   Paths  : bip-0374/test_vectors_generate_proof.csv  (14 rows)
//            bip-0374/test_vectors_verify_proof.csv    (17 rows)
//   Commit : 8455d73ddfd763c1057e176d4919b0b061c786f6
//   License: BSD-2-Clause (bitcoin/bips BIP-374 is BSD-2-Clause licensed).
//   An empty "message" cell means m is ABSENT (not 32 zero bytes). The
//   "INFINITY" point_B cell is the point at infinity.
//
// Every row is run through BOTH the C++ API (secp256k1::bip374) and the C ABI
// (ufsecp_bip374_dleq_prove / ufsecp_bip374_dleq_verify) and must match
// byte-exactly (generate) / exactly in verdict (verify).
//
// NEGATIVE FIXTURES (this file):
//   [N1] flipped e or s bit       [N2] wrong / absent / added message
//   [N3] swapped B and C          [N4] A != a*G
//   [N5] infinity / undecodable point encodings (C++ and C ABI)
//   [N6] a = 0, a = n, a = n+1, a = 2^256-1 via the C ABI (BAD_KEY, zeroed)
//   [N7] NULL arguments (NULL_ARG; proof_out zeroed whenever non-NULL)
//   [N8] e >= n / s >= n -> BAD_INPUT; e = s = 0 -> VERIFY_FAIL
//   [N9] C++ vs C ABI parity on derived inputs (generator G and custom G)
//   [N10] off-curve B / G / A / C built through the C++ Point API
//         (GenerateProof fails closed with a zeroed proof; VerifyProof rejects)
// ============================================================================

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <utility>

#include "secp256k1/bip374.hpp"
#include "secp256k1/ct/point.hpp"
#include "secp256k1/point.hpp"
#include "secp256k1/scalar.hpp"
#include "secp256k1/sha256.hpp"
#include "ufsecp/ufsecp.h"

using secp256k1::fast::Point;
using secp256k1::fast::Scalar;
namespace bip374 = secp256k1::bip374;

static int g_pass = 0, g_fail = 0;

#include "audit_check.hpp"

namespace {

struct GenVector {
    int index;
    const char* G;
    const char* a;
    const char* B;        // "INFINITY" for the point at infinity
    const char* r;
    const char* m;        // "" = no message
    const char* proof;    // "INVALID" = generation must fail
    const char* comment;
};

struct VerifyVector {
    int index;
    const char* G;
    const char* A;
    const char* B;
    const char* C;
    const char* proof;
    const char* m;        // "" = no message
    bool expected;
    const char* comment;
};

// ---- Official vectors (bitcoin/bips@8455d73d, bip-0374/*.csv) ------------
static const GenVector kGenVectors[] = {
    {0, "02cef38f55e78b321a1f785cb1c6e33dfcef9784c18bdc4e279801c449ccdfb88e", "07ff93d43f1012a5d4a44aba55240212ed39c87b3344e46757d99f24177fc576", "02dad4b35c2379ba8334c9a5dda8f6e6d5cd575a7cc9d3ca4faaac51839daaa30f", "cb979b0fc8ccc7f237751e719d992fcc324b6500af33999cd54a3e5c05fb1ea4", "efb07d4b382d3da1079fbf24df623ba6c2e4c764993bbfa6dd7a4fe4aaf33859", "7e7e934169e0bf4706e6b29e5a621c7fe199a524744a25af80071e111c0e2e94118e730d8add118dd2ee4f7d1cc183e1b87168362d1a6f85c16d8671a3fc7a8a", "Success case 1"},
    {1, "02464e351831efedb755223cabbf664f10564b4742c725c023034bc928ed339e0e", "f4e9172285393c6ada994c811b3e50fc47e96421ea7e54f4a4e459528d4cf562", "03fe589b0fa23f060f6d4d1e76b9b19d5bb3db0e56d39a4303913de0e706463008", "75f12482b9209dae12230ea1f8bf69723a1b447d361db8f510dd9ab33556fd4c", "76184ce9eea5b339ebf5304b57452c1ada1466610f0a58574d6c496798cee04b", "6b4521a8363a7ebc5d95ac6ec6b64db81fcf21795187d7c4600c42b73fb4fb9870ab8d106c0fd2d292c1710e10437b20575ddb3cb32eb77a5618d94ddba600f2", "Success case 2"},
    {2, "0222db2054fef98344352a13bc0304a71da7b5e9a2f7fd1f3c9f3519a3d9377fb7", "589476913e763b60d5c2a5bfb39230ec669caac1b44312e9bcd2d3f4473abfef", "03bc7a19970c812118f74ba659b491e00dade6096ff62d1afe032a92b8671498ed", "4da1c4c4b0f9db4eb6b2e5cb648d7e8a0aa35aa5c4ec4d07f096e0e03deca366", "66503623468a78cfcef47888c85e0010ecd897f441d263448bfc7a89b882ab20", "12aa2aa469b3c037871a09d18ab18d3840219b1ed169f6ef9deae6d927949884a459705ae89a57522224ce3482dee00a41ba511188ae60efdeb736223eb66e7b", "Success case 3"},
    {3, "03dfa65bd3711eba75fa1996a0c1d95a4419bd835304152d9aa6efa590670f2af6", "24d0ed3fc189eb1b64e5dc9dd4af0f3c8c143b0c79cb5fcca0dfa08a11cc60a1", "03b51081323d38fb0b75f0c1ec6755fdb79c239c327ca11269fe68ba8a878b704e", "31a68d6db27f6404bbceff646ff1b26a34704a0105a36c5a845d0257cea19c9b", "f2996b3766d123a949e65541baf1d89d446360d05af51bd93f0445d8c472c952", "7907653d29c5722ae44510e7f2839f253450aefc833b7e0a3b38384032f847f2cf41136b2fe6a558ad125287d20c0117f2a30c4ac0c4cebbcfa1dd3a69d84200", "Success case 4"},
    {4, "02b15de5a3aefcfe2473916c76e619b5800ac7250ef93a9e6e0dd1505104fc58e7", "73fffa796edb72d111b5e0bbda1608f098ac98120796f971b438691e1bfb7b96", "03a4692be176ff89a972de9cc407083096847b950d1cae72b947665a3d5f4c2f01", "1cdfb4d7cce5e50783299896a471a44e6aa2c5e2100d6c37987c6b40503c6162", "0ceb45f560f2cf6b76a139ffe2c47c5ca6d26d6a3a210e59f197413bbec040b4", "02277ca5a7acfe8ae13c2db4a8f74489d0ba100ed8b082381ddb6522c4510718ab88b8dbbd785c388ade79586cf6416f3c47a79670af84abccc788a5d9f2e327", "Success case 5"},
    {5, "0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798", "c08ca8e0bb59769fc6a4e078456284e00ea34f65add988c246e1bba85824ccdc", "034bccb1c570ac1f3bc42d61fe35de605b99626501ccb20297e1acbbf2d7152aa1", "c8d7056abd4726eb5a0f198740af14d6c1f0c16e5d7a37eaec621b661e669ac4", "", "503562d36910cd2d61a4d07c8ff680265c713e63dde0dcb88e6ea3c58597bdc05b86db9af95eccc475ce2177f941c118fefed20227d4ce8ce9557cb008758de6", "Success case 6"},
    {6, "0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798", "8e641ba6bf7f64eec76005a29585a5035376375f33e331215aedfe03b8e80e7a", "0231c64e3efa506fdad6aad0f6084d5f6739de7f448d7e66f9d22f842638f41d60", "02a7b2e2f5a5e9b1078dbb160502a32491fe80a091e91dd92cf77b0b7d90970f", "35841ca532846e1cdd23a3d107824343584f88eff580929469865eae8355ee3c", "5c7b27a33210750e9de8679d9f43497cf9f12ac642cde0a1fc26443aa2fc89bf71aabf7bac89f5d8a96cbe86daba155fa74d6f3e111136179e53b04eb6d7807f", "Success case 7"},
    {7, "0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798", "cfb9a7ecc49bea4f2e2ee34c38a6f48b5cd5bd06f4e4d4ffb45905b3d26db842", "021cb81121a00f89769903305a367ad3cc02d5b402b12c026e06ac94bde28cd608", "d38466b77484154a3fcb3151094c1c8a845c73a3c036b3a8ebffd8ef62c9047f", "22616bb5fb2d7c68270f305122f2a09e833239c4b1c9a04e285119fb606ac794", "78a5544afa75bf152653fe55fb76926f2f65131bf090972a0b0b37d310c28a6bde0e7bfacc10ac12d36f55316ba134b6ba0b844a65ae05cad53c0b296c6639bb", "Success case 8"},
    {8, "0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798", "0000000000000000000000000000000000000000000000000000000000000001", "021cb81121a00f89769903305a367ad3cc02d5b402b12c026e06ac94bde28cd608", "d38466b77484154a3fcb3151094c1c8a845c73a3c036b3a8ebffd8ef62c9047f", "22616bb5fb2d7c68270f305122f2a09e833239c4b1c9a04e285119fb606ac794", "fb00c556ac6a084b9eb9b7e0f612f8bcc97c6c2602e2b1a18dfe1459c790c06a04ec11baec2cab0b791f275d9b494ecd51a3599c7a9785053aee2c255e336bd9", "Success case (a=1)"},
    {9, "0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798", "fffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364140", "021cb81121a00f89769903305a367ad3cc02d5b402b12c026e06ac94bde28cd608", "d38466b77484154a3fcb3151094c1c8a845c73a3c036b3a8ebffd8ef62c9047f", "22616bb5fb2d7c68270f305122f2a09e833239c4b1c9a04e285119fb606ac794", "c1267f0fdcd6c01c9633ea287faa4352092a68726e127bdd64668a4d4201d937b798288bf15cea9f7b25f0e7ef37d3e63fc4fede9cced31146784ed2035f2476", "Success case (a=N-1 [group order - 1])"},
    {10, "0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798", "0000000000000000000000000000000000000000000000000000000000000000", "021cb81121a00f89769903305a367ad3cc02d5b402b12c026e06ac94bde28cd608", "d38466b77484154a3fcb3151094c1c8a845c73a3c036b3a8ebffd8ef62c9047f", "22616bb5fb2d7c68270f305122f2a09e833239c4b1c9a04e285119fb606ac794", "INVALID", "Failure case (a=0)"},
    {11, "0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798", "fffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364141", "021cb81121a00f89769903305a367ad3cc02d5b402b12c026e06ac94bde28cd608", "d38466b77484154a3fcb3151094c1c8a845c73a3c036b3a8ebffd8ef62c9047f", "22616bb5fb2d7c68270f305122f2a09e833239c4b1c9a04e285119fb606ac794", "INVALID", "Failure case (a=N [group order])"},
    {12, "0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798", "fffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364142", "021cb81121a00f89769903305a367ad3cc02d5b402b12c026e06ac94bde28cd608", "d38466b77484154a3fcb3151094c1c8a845c73a3c036b3a8ebffd8ef62c9047f", "22616bb5fb2d7c68270f305122f2a09e833239c4b1c9a04e285119fb606ac794", "INVALID", "Failure case (a=N+1 [group order + 1])"},
    {13, "0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798", "cfb9a7ecc49bea4f2e2ee34c38a6f48b5cd5bd06f4e4d4ffb45905b3d26db842", "INFINITY", "d38466b77484154a3fcb3151094c1c8a845c73a3c036b3a8ebffd8ef62c9047f", "22616bb5fb2d7c68270f305122f2a09e833239c4b1c9a04e285119fb606ac794", "INVALID", "Failure case (B is point at infinity)"},
};

static const VerifyVector kVerifyVectors[] = {
    {0, "02cef38f55e78b321a1f785cb1c6e33dfcef9784c18bdc4e279801c449ccdfb88e", "02b540b22c2c5ef0dc886abdaad27498453d893265560bc08a187319af6f845f58", "02dad4b35c2379ba8334c9a5dda8f6e6d5cd575a7cc9d3ca4faaac51839daaa30f", "03fefe00951dcd0ef10b12523393c2b8113119de4fdeeab320694e96bdccd2775b", "7e7e934169e0bf4706e6b29e5a621c7fe199a524744a25af80071e111c0e2e94118e730d8add118dd2ee4f7d1cc183e1b87168362d1a6f85c16d8671a3fc7a8a", "efb07d4b382d3da1079fbf24df623ba6c2e4c764993bbfa6dd7a4fe4aaf33859", true, "Success case 1"},
    {1, "02464e351831efedb755223cabbf664f10564b4742c725c023034bc928ed339e0e", "032baaf1b10845a51b551196984a91efe2adf9d41b92bec3927218e6e4ca344002", "03fe589b0fa23f060f6d4d1e76b9b19d5bb3db0e56d39a4303913de0e706463008", "031f59aa1df22190e00380d8c5941adf899f596593765a1251005fd24f2bf7c884", "6b4521a8363a7ebc5d95ac6ec6b64db81fcf21795187d7c4600c42b73fb4fb9870ab8d106c0fd2d292c1710e10437b20575ddb3cb32eb77a5618d94ddba600f2", "76184ce9eea5b339ebf5304b57452c1ada1466610f0a58574d6c496798cee04b", true, "Success case 2"},
    {2, "0222db2054fef98344352a13bc0304a71da7b5e9a2f7fd1f3c9f3519a3d9377fb7", "026aa26fcd626f8f55295859e9f8dd1f103149dd64d77c2bbba1bcf33bb37ebaa2", "03bc7a19970c812118f74ba659b491e00dade6096ff62d1afe032a92b8671498ed", "035628d1a69910daef614c7cae68d71ece55c5908af2360629e25c1b7de21eeb4b", "12aa2aa469b3c037871a09d18ab18d3840219b1ed169f6ef9deae6d927949884a459705ae89a57522224ce3482dee00a41ba511188ae60efdeb736223eb66e7b", "66503623468a78cfcef47888c85e0010ecd897f441d263448bfc7a89b882ab20", true, "Success case 3"},
    {3, "03dfa65bd3711eba75fa1996a0c1d95a4419bd835304152d9aa6efa590670f2af6", "031bf61ba89009ee1266c9003a72e8e07d77877678ccda7f15325aadcd64ed186b", "03b51081323d38fb0b75f0c1ec6755fdb79c239c327ca11269fe68ba8a878b704e", "02d1b1f37a80217ba73785babfa63251052775f9d3ca65060054033288b7a3f66b", "7907653d29c5722ae44510e7f2839f253450aefc833b7e0a3b38384032f847f2cf41136b2fe6a558ad125287d20c0117f2a30c4ac0c4cebbcfa1dd3a69d84200", "f2996b3766d123a949e65541baf1d89d446360d05af51bd93f0445d8c472c952", true, "Success case 4"},
    {4, "02b15de5a3aefcfe2473916c76e619b5800ac7250ef93a9e6e0dd1505104fc58e7", "0296c8e00dda60bb5565b77371ff913091978646b58ccf218bc591f68a75232e6e", "03a4692be176ff89a972de9cc407083096847b950d1cae72b947665a3d5f4c2f01", "03a7a7f9527fd387c2b2ce0c76669d646c78a3b470a4b34d3a2dabafc8505ef472", "02277ca5a7acfe8ae13c2db4a8f74489d0ba100ed8b082381ddb6522c4510718ab88b8dbbd785c388ade79586cf6416f3c47a79670af84abccc788a5d9f2e327", "0ceb45f560f2cf6b76a139ffe2c47c5ca6d26d6a3a210e59f197413bbec040b4", true, "Success case 5"},
    {5, "0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798", "02637b2c3ea8ca80b9caecc50f4134c86ae9cf7a269133e7afc71f30e3a3cda60c", "034bccb1c570ac1f3bc42d61fe35de605b99626501ccb20297e1acbbf2d7152aa1", "0285b826c8dd175805901906b6c9b4140a30cbcc94c6e7dcf36476038bf90d4718", "503562d36910cd2d61a4d07c8ff680265c713e63dde0dcb88e6ea3c58597bdc05b86db9af95eccc475ce2177f941c118fefed20227d4ce8ce9557cb008758de6", "", true, "Success case 6"},
    {6, "0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798", "02983a72b4cb44d4322641a7b2001900cd6ae0908a610546c73ed126accdba0514", "0231c64e3efa506fdad6aad0f6084d5f6739de7f448d7e66f9d22f842638f41d60", "03af1bc14b384eda28398df6a7900e567c5b6f6613cafce5027b98be015286f71b", "5c7b27a33210750e9de8679d9f43497cf9f12ac642cde0a1fc26443aa2fc89bf71aabf7bac89f5d8a96cbe86daba155fa74d6f3e111136179e53b04eb6d7807f", "35841ca532846e1cdd23a3d107824343584f88eff580929469865eae8355ee3c", true, "Success case 7"},
    {7, "0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798", "03611410561c35dae13135e4ad8094baac9bbcf2f4e18498181a8ff8a6d43be9d9", "021cb81121a00f89769903305a367ad3cc02d5b402b12c026e06ac94bde28cd608", "03d9a98624c0c74fc7eebd39ed84175f80d03c774908e75ca737a0745d1c64e20a", "78a5544afa75bf152653fe55fb76926f2f65131bf090972a0b0b37d310c28a6bde0e7bfacc10ac12d36f55316ba134b6ba0b844a65ae05cad53c0b296c6639bb", "22616bb5fb2d7c68270f305122f2a09e833239c4b1c9a04e285119fb606ac794", true, "Success case 8"},
    {8, "0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798", "03611410561c35dae13135e4ad8094baac9bbcf2f4e18498181a8ff8a6d43be9d9", "03d9a98624c0c74fc7eebd39ed84175f80d03c774908e75ca737a0745d1c64e20a", "021cb81121a00f89769903305a367ad3cc02d5b402b12c026e06ac94bde28cd608", "78a5544afa75bf152653fe55fb76926f2f65131bf090972a0b0b37d310c28a6bde0e7bfacc10ac12d36f55316ba134b6ba0b844a65ae05cad53c0b296c6639bb", "22616bb5fb2d7c68270f305122f2a09e833239c4b1c9a04e285119fb606ac794", false, "Swapped points case 1"},
    {9, "0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798", "021cb81121a00f89769903305a367ad3cc02d5b402b12c026e06ac94bde28cd608", "03611410561c35dae13135e4ad8094baac9bbcf2f4e18498181a8ff8a6d43be9d9", "03d9a98624c0c74fc7eebd39ed84175f80d03c774908e75ca737a0745d1c64e20a", "78a5544afa75bf152653fe55fb76926f2f65131bf090972a0b0b37d310c28a6bde0e7bfacc10ac12d36f55316ba134b6ba0b844a65ae05cad53c0b296c6639bb", "22616bb5fb2d7c68270f305122f2a09e833239c4b1c9a04e285119fb606ac794", false, "Swapped points case 2"},
    {10, "0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798", "021cb81121a00f89769903305a367ad3cc02d5b402b12c026e06ac94bde28cd608", "03d9a98624c0c74fc7eebd39ed84175f80d03c774908e75ca737a0745d1c64e20a", "03611410561c35dae13135e4ad8094baac9bbcf2f4e18498181a8ff8a6d43be9d9", "78a5544afa75bf152653fe55fb76926f2f65131bf090972a0b0b37d310c28a6bde0e7bfacc10ac12d36f55316ba134b6ba0b844a65ae05cad53c0b296c6639bb", "22616bb5fb2d7c68270f305122f2a09e833239c4b1c9a04e285119fb606ac794", false, "Swapped points case 3"},
    {11, "0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798", "03d9a98624c0c74fc7eebd39ed84175f80d03c774908e75ca737a0745d1c64e20a", "03611410561c35dae13135e4ad8094baac9bbcf2f4e18498181a8ff8a6d43be9d9", "021cb81121a00f89769903305a367ad3cc02d5b402b12c026e06ac94bde28cd608", "78a5544afa75bf152653fe55fb76926f2f65131bf090972a0b0b37d310c28a6bde0e7bfacc10ac12d36f55316ba134b6ba0b844a65ae05cad53c0b296c6639bb", "22616bb5fb2d7c68270f305122f2a09e833239c4b1c9a04e285119fb606ac794", false, "Swapped points case 4"},
    {12, "0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798", "03d9a98624c0c74fc7eebd39ed84175f80d03c774908e75ca737a0745d1c64e20a", "021cb81121a00f89769903305a367ad3cc02d5b402b12c026e06ac94bde28cd608", "03611410561c35dae13135e4ad8094baac9bbcf2f4e18498181a8ff8a6d43be9d9", "78a5544afa75bf152653fe55fb76926f2f65131bf090972a0b0b37d310c28a6bde0e7bfacc10ac12d36f55316ba134b6ba0b844a65ae05cad53c0b296c6639bb", "22616bb5fb2d7c68270f305122f2a09e833239c4b1c9a04e285119fb606ac794", false, "Swapped points case 5"},
    {13, "0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798", "03611410561c35dae13135e4ad8094baac9bbcf2f4e18498181a8ff8a6d43be9d9", "021cb81121a00f89769903305a367ad3cc02d5b402b12c026e06ac94bde28cd608", "03d9a98624c0c74fc7eebd39ed84175f80d03c774908e75ca737a0745d1c64e20a", "78a5544afa75bf152653fe55fb76926f2f65131ff090972a0b0b37d310c28a6bde0e7bfacc10ac12d36f55316ba134b6ba0b844a65ae05cad53c0b296c6639bb", "22616bb5fb2d7c68270f305122f2a09e833239c4b1c9a04e285119fb606ac794", false, "Tampered proof (random bit-flip)"},
    {14, "0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798", "03611410561c35dae13135e4ad8094baac9bbcf2f4e18498181a8ff8a6d43be9d9", "021cb81121a00f89769903305a367ad3cc02d5b402b12c026e06ac94bde28cd608", "03d9a98624c0c74fc7eebd39ed84175f80d03c774908e75ca737a0745d1c64e20a", "78a5544afa75bf152653fe55fb76926f2f65131bf090972a0b0b37d310c28a6bde0e7bfacc10ac12d36f55316ba134b6ba0b844a65ae05cad53c0b296c6639bb", "22616bb5fb6d7c68270f305122f2a09e833239c4b1c9a04e285119fb606ac794", false, "Tampered message (random bit-flip)"},
    {15, "0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798", "03611410561c35dae13135e4ad8094baac9bbcf2f4e18498181a8ff8a6d43be9d9", "021cb81121a00f89769903305a367ad3cc02d5b402b12c026e06ac94bde28cd608", "03d9a98624c0c74fc7eebd39ed84175f80d03c774908e75ca737a0745d1c64e20a", "fffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364141de0e7bfacc10ac12d36f55316ba134b6ba0b844a65ae05cad53c0b296c6639bb", "22616bb5fb2d7c68270f305122f2a09e833239c4b1c9a04e285119fb606ac794", false, "Proof with e equal to curve order"},
    {16, "0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798", "03611410561c35dae13135e4ad8094baac9bbcf2f4e18498181a8ff8a6d43be9d9", "021cb81121a00f89769903305a367ad3cc02d5b402b12c026e06ac94bde28cd608", "03d9a98624c0c74fc7eebd39ed84175f80d03c774908e75ca737a0745d1c64e20a", "78a5544afa75bf152653fe55fb76926f2f65131bf090972a0b0b37d310c28a6bfffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364141", "22616bb5fb2d7c68270f305122f2a09e833239c4b1c9a04e285119fb606ac794", false, "Proof with s equal to curve order"},
};

// ---- Helpers ---------------------------------------------------------------

int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

// Decodes exactly len bytes; returns false on a length or digit mismatch.
bool unhex(const char* hex, std::uint8_t* out, std::size_t len) {
    if (std::strlen(hex) != len * 2) return false;
    for (std::size_t i = 0; i < len; ++i) {
        int const hi = hex_nibble(hex[2 * i]);
        int const lo = hex_nibble(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return false;
        out[i] = static_cast<std::uint8_t>((hi << 4) | lo);
    }
    return true;
}

// Strict SEC1 compressed decode for the C++ path. Mirrors the ABI parser:
// prefix 02/03, x < p, x on the curve; anything else -> infinity.
Point decode_point(const std::uint8_t in[33]) {
    if (in[0] != 0x02 && in[0] != 0x03) return Point::infinity();
    secp256k1::fast::FieldElement x;
    if (!secp256k1::fast::FieldElement::parse_bytes_strict(in + 1, x)) return Point::infinity();
    auto const y2 = x * x * x + secp256k1::fast::FieldElement::from_uint64(7);
    auto y = y2.sqrt();
    if (!(y * y == y2)) return Point::infinity();
    bool const odd = (y.to_bytes()[31] & 1U) != 0;
    if (odd != (in[0] == 0x03)) y = secp256k1::fast::FieldElement::zero() - y;
    return Point::from_affine(x, y);
}

Point point_from_hex(const char* hex, std::array<std::uint8_t, 33>& enc) {
    if (std::strcmp(hex, "INFINITY") == 0) {
        enc.fill(0);  // no 33-byte encoding exists; the ABI must reject this
        return Point::infinity();
    }
    if (!unhex(hex, enc.data(), 33)) {
        enc.fill(0);
        return Point::infinity();
    }
    return decode_point(enc.data());
}

bool all_zero(const std::uint8_t* p, std::size_t n) {
    std::uint8_t acc = 0;
    for (std::size_t i = 0; i < n; ++i) acc |= p[i];
    return acc == 0;
}

using Bytes32 = std::array<std::uint8_t, 32>;
using Bytes33 = std::array<std::uint8_t, 33>;

Bytes32 derive32(const char* label, std::uint32_t i) {
    std::uint8_t buf[64] = {};
    std::size_t const n = std::strlen(label);
    std::memcpy(buf, label, n < 48 ? n : 48);
    buf[60] = static_cast<std::uint8_t>(i >> 24);
    buf[61] = static_cast<std::uint8_t>(i >> 16);
    buf[62] = static_cast<std::uint8_t>(i >> 8);
    buf[63] = static_cast<std::uint8_t>(i);
    return secp256k1::SHA256::hash(buf, sizeof(buf));
}

// One valid statement used by the negative fixtures.
struct Statement {
    Point G, A, B, C;
    Bytes33 G33{}, A33{}, B33{}, C33{};
    Bytes32 a{}, r{}, m{};
    bool has_m = true;
    bip374::Proof proof{};
};

bool make_statement(const GenVector& v, Statement& st) {
    st.G = point_from_hex(v.G, st.G33);
    st.B = point_from_hex(v.B, st.B33);
    if (!unhex(v.a, st.a.data(), 32) || !unhex(v.r, st.r.data(), 32)) return false;
    st.has_m = v.m[0] != '\0';
    if (st.has_m && !unhex(v.m, st.m.data(), 32)) return false;
    Scalar a;
    if (!Scalar::parse_bytes_strict_nonzero(st.a, a)) return false;
    st.A = st.G.scalar_mul(a);
    st.C = st.B.scalar_mul(a);
    st.A33 = st.A.to_compressed();
    st.C33 = st.C.to_compressed();
    return bip374::GenerateProof(st.a, st.B, st.r, st.G, st.has_m ? &st.m : nullptr, st.proof);
}

bool cpp_verify(const Statement& st, const bip374::Proof& proof) {
    return bip374::VerifyProof(st.A, st.B, st.C, proof, st.G, st.has_m ? &st.m : nullptr);
}

int abi_verify(ufsecp_ctx* ctx, const Statement& st, const std::uint8_t* proof) {
    return ufsecp_bip374_dleq_verify(ctx, st.A33.data(), st.B33.data(), st.C33.data(),
                                     proof, st.G33.data(), st.has_m ? st.m.data() : nullptr);
}

// ---- Official generate vectors ------------------------------------------

void test_official_generate(ufsecp_ctx* ctx) {
    (void)std::printf("  [1] official generate_proof vectors (C++ and C ABI)\n");
    int rows = 0;
    for (const auto& v : kGenVectors) {
        ++rows;
        char label[160];
        Bytes33 G33{}, B33{};
        Point const G = point_from_hex(v.G, G33);
        Point const B = point_from_hex(v.B, B33);
        Bytes32 a{}, r{}, m{};
        bool const parsed = unhex(v.a, a.data(), 32) && unhex(v.r, r.data(), 32);
        bool const has_m = v.m[0] != '\0';
        bool const m_ok = !has_m || unhex(v.m, m.data(), 32);
        (void)std::snprintf(label, sizeof(label), "gen row %d parses (%s)", v.index, v.comment);
        CHECK(parsed && m_ok && !G.is_infinity(), label);
        bool const expect_ok = std::strcmp(v.proof, "INVALID") != 0;
        bip374::Proof expected{};
        if (expect_ok) {
            (void)std::snprintf(label, sizeof(label), "gen row %d expected proof parses", v.index);
            CHECK(unhex(v.proof, expected.data(), 64), label);
        }

        // C++ API
        bip374::Proof proof;
        proof.fill(0xA5);
        bool const ok = bip374::GenerateProof(a, B, r, G, has_m ? &m : nullptr, proof);
        (void)std::snprintf(label, sizeof(label), "gen row %d C++ verdict (%s)", v.index, v.comment);
        CHECK(ok == expect_ok, label);
        if (expect_ok) {
            (void)std::snprintf(label, sizeof(label), "gen row %d C++ proof byte-exact", v.index);
            CHECK(proof == expected, label);
        } else {
            (void)std::snprintf(label, sizeof(label), "gen row %d C++ failure zeroes proof", v.index);
            CHECK(all_zero(proof.data(), proof.size()), label);
        }

        // C ABI
        std::uint8_t out[UFSECP_BIP374_DLEQ_PROOF_LEN];
        std::memset(out, 0xA5, sizeof(out));
        int const rc = ufsecp_bip374_dleq_prove(ctx, a.data(), B33.data(), r.data(), G33.data(),
                                                has_m ? m.data() : nullptr, out);
        if (expect_ok) {
            (void)std::snprintf(label, sizeof(label), "gen row %d ABI rc == OK", v.index);
            CHECK(rc == UFSECP_OK, label);
            (void)std::snprintf(label, sizeof(label), "gen row %d ABI proof byte-exact", v.index);
            CHECK(std::memcmp(out, expected.data(), 64) == 0, label);
        } else {
            // Rows 10-12: a = 0 / n / n+1 -> BAD_KEY. Row 13: B = infinity -> BAD_PUBKEY.
            int const want = (std::strcmp(v.B, "INFINITY") == 0) ? UFSECP_ERR_BAD_PUBKEY
                                                                 : UFSECP_ERR_BAD_KEY;
            (void)std::snprintf(label, sizeof(label), "gen row %d ABI rc == %d (got %d)", v.index, want, rc);
            CHECK(rc == want, label);
            (void)std::snprintf(label, sizeof(label), "gen row %d ABI failure zeroes proof_out", v.index);
            CHECK(all_zero(out, sizeof(out)), label);
        }
    }
    CHECK(rows == 14, "all 14 generate_proof rows executed");
}

// ---- Official verify vectors --------------------------------------------

void test_official_verify(ufsecp_ctx* ctx) {
    (void)std::printf("  [2] official verify_proof vectors (C++ and C ABI)\n");
    int rows = 0;
    for (const auto& v : kVerifyVectors) {
        ++rows;
        char label[160];
        Bytes33 G33{}, A33{}, B33{}, C33{};
        Point const G = point_from_hex(v.G, G33);
        Point const A = point_from_hex(v.A, A33);
        Point const B = point_from_hex(v.B, B33);
        Point const C = point_from_hex(v.C, C33);
        bip374::Proof proof{};
        Bytes32 m{};
        bool const has_m = v.m[0] != '\0';
        bool const parsed = unhex(v.proof, proof.data(), 64) && (!has_m || unhex(v.m, m.data(), 32));
        (void)std::snprintf(label, sizeof(label), "verify row %d parses (%s)", v.index, v.comment);
        CHECK(parsed && !G.is_infinity() && !A.is_infinity() && !B.is_infinity() && !C.is_infinity(), label);

        bool const ok = bip374::VerifyProof(A, B, C, proof, G, has_m ? &m : nullptr);
        (void)std::snprintf(label, sizeof(label), "verify row %d C++ verdict == %s (%s)",
                            v.index, v.expected ? "TRUE" : "FALSE", v.comment);
        CHECK(ok == v.expected, label);

        int const rc = ufsecp_bip374_dleq_verify(ctx, A33.data(), B33.data(), C33.data(),
                                                 proof.data(), G33.data(), has_m ? m.data() : nullptr);
        int want = UFSECP_OK;
        if (!v.expected) {
            // Rows 15/16 carry e = n / s = n: a malformed proof, not a failed equation.
            want = (v.index == 15 || v.index == 16) ? UFSECP_ERR_BAD_INPUT : UFSECP_ERR_VERIFY_FAIL;
        }
        (void)std::snprintf(label, sizeof(label), "verify row %d ABI rc == %d (got %d)", v.index, want, rc);
        CHECK(rc == want, label);
    }
    CHECK(rows == 17, "all 17 verify_proof rows executed");
}

// ---- Negative fixtures ------------------------------------------------------

void test_tamper(ufsecp_ctx* ctx, const Statement& st, const char* tag) {
    char label[160];
    (void)std::snprintf(label, sizeof(label), "%s: baseline proof verifies (C++)", tag);
    CHECK(cpp_verify(st, st.proof), label);
    (void)std::snprintf(label, sizeof(label), "%s: baseline proof verifies (ABI)", tag);
    CHECK(abi_verify(ctx, st, st.proof.data()) == UFSECP_OK, label);

    // [N1] flipped e or s bit: every byte position, rotating bit index.
    int rejected_cpp = 0, rejected_abi = 0;
    for (std::size_t i = 0; i < 64; ++i) {
        bip374::Proof bad = st.proof;
        bad[i] = static_cast<std::uint8_t>(bad[i] ^ (1U << (i % 8)));
        if (!cpp_verify(st, bad)) ++rejected_cpp;
        if (abi_verify(ctx, st, bad.data()) != UFSECP_OK) ++rejected_abi;
    }
    (void)std::snprintf(label, sizeof(label), "%s [N1]: all 64 single-bit flips of e||s rejected (C++)", tag);
    CHECK(rejected_cpp == 64, label);
    (void)std::snprintf(label, sizeof(label), "%s [N1]: all 64 single-bit flips of e||s rejected (ABI)", tag);
    CHECK(rejected_abi == 64, label);

    // [N2] wrong message.
    {
        Statement w = st;
        if (w.has_m) {
            w.m[0] ^= 0x01;
            CHECK(!cpp_verify(w, st.proof), "[N2] flipped message bit rejected (C++)");
            CHECK(abi_verify(ctx, w, st.proof.data()) == UFSECP_ERR_VERIFY_FAIL,
                  "[N2] flipped message bit rejected (ABI)");
            w.has_m = false;
            CHECK(!cpp_verify(w, st.proof), "[N2] message dropped rejected (C++)");
            CHECK(abi_verify(ctx, w, st.proof.data()) == UFSECP_ERR_VERIFY_FAIL,
                  "[N2] message dropped rejected (ABI)");
        } else {
            w.has_m = true;
            w.m.fill(0);
            CHECK(!cpp_verify(w, st.proof), "[N2] absent message != 32 zero bytes (C++)");
            CHECK(abi_verify(ctx, w, st.proof.data()) == UFSECP_ERR_VERIFY_FAIL,
                  "[N2] absent message != 32 zero bytes (ABI)");
        }
    }

    // [N3] swapped B and C.
    {
        Statement w = st;
        std::swap(w.B, w.C);
        std::swap(w.B33, w.C33);
        (void)std::snprintf(label, sizeof(label), "%s [N3]: swapped B/C rejected (C++)", tag);
        CHECK(!cpp_verify(w, st.proof), label);
        (void)std::snprintf(label, sizeof(label), "%s [N3]: swapped B/C rejected (ABI)", tag);
        CHECK(abi_verify(ctx, w, st.proof.data()) == UFSECP_ERR_VERIFY_FAIL, label);
    }

    // [N4] A != a*G: use (a+1)*G.
    {
        Statement w = st;
        Scalar a;
        (void)Scalar::parse_bytes_strict_nonzero(st.a, a);
        w.A = st.G.scalar_mul(a + Scalar::one());
        w.A33 = w.A.to_compressed();
        (void)std::snprintf(label, sizeof(label), "%s [N4]: A = (a+1)*G rejected (C++)", tag);
        CHECK(!cpp_verify(w, st.proof), label);
        (void)std::snprintf(label, sizeof(label), "%s [N4]: A = (a+1)*G rejected (ABI)", tag);
        CHECK(abi_verify(ctx, w, st.proof.data()) == UFSECP_ERR_VERIFY_FAIL, label);
    }

    // [N5] infinity in each verify slot (C++).
    {
        bip374::Proof const& p = st.proof;
        const Bytes32* mp = st.has_m ? &st.m : nullptr;
        Point const inf = Point::infinity();
        CHECK(!bip374::VerifyProof(inf, st.B, st.C, p, st.G, mp), "[N5] C++ verify: A = infinity rejected");
        CHECK(!bip374::VerifyProof(st.A, inf, st.C, p, st.G, mp), "[N5] C++ verify: B = infinity rejected");
        CHECK(!bip374::VerifyProof(st.A, st.B, inf, p, st.G, mp), "[N5] C++ verify: C = infinity rejected");
        CHECK(!bip374::VerifyProof(st.A, st.B, st.C, p, inf, mp), "[N5] C++ verify: G = infinity rejected");
        bip374::Proof out;
        out.fill(0xA5);
        CHECK(!bip374::GenerateProof(st.a, st.B, st.r, inf, mp, out) && all_zero(out.data(), 64),
              "[N5] C++ generate: G = infinity fails closed (zeroed)");
        out.fill(0xA5);
        CHECK(!bip374::GenerateProof(st.a, inf, st.r, st.G, mp, out) && all_zero(out.data(), 64),
              "[N5] C++ generate: B = infinity fails closed (zeroed)");
    }

    // [N10] off-curve points built through the C++ Point API (invalid-curve
    // oracle guard). (Gx, Gy+1) and (1, 1) satisfy no y^2 = x^3 + 7.
    {
        const Bytes32* mp = st.has_m ? &st.m : nullptr;
        Point const off1 = Point::from_hex(
            "79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798",
            "483ada7726a3c4655da4fbfc0e1108a8fd17b448a68554199c47d08ffb10d4b9");
        Point const off2 = Point::from_hex(
            "0000000000000000000000000000000000000000000000000000000000000001",
            "0000000000000000000000000000000000000000000000000000000000000001");
        CHECK(!off1.is_infinity() && secp256k1::ct::point_is_on_curve(off1) == 0 &&
              !off2.is_infinity() && secp256k1::ct::point_is_on_curve(off2) == 0,
              "[N10] fixtures are finite and off-curve");
        Point const offs[2] = {off1, off2};
        for (int i = 0; i < 2; ++i) {
            char label[160];
            bip374::Proof out;
            out.fill(0xA5);
            (void)std::snprintf(label, sizeof(label), "[N10] C++ generate: off-curve B #%d fails closed (zeroed)", i);
            CHECK(!bip374::GenerateProof(st.a, offs[i], st.r, st.G, mp, out) && all_zero(out.data(), 64), label);
            out.fill(0xA5);
            (void)std::snprintf(label, sizeof(label), "[N10] C++ generate: off-curve G #%d fails closed (zeroed)", i);
            CHECK(!bip374::GenerateProof(st.a, st.B, st.r, offs[i], mp, out) && all_zero(out.data(), 64), label);
            (void)std::snprintf(label, sizeof(label), "[N10] C++ verify: off-curve A/B/C/G #%d rejected", i);
            CHECK(!bip374::VerifyProof(offs[i], st.B, st.C, st.proof, st.G, mp) &&
                  !bip374::VerifyProof(st.A, offs[i], st.C, st.proof, st.G, mp) &&
                  !bip374::VerifyProof(st.A, st.B, offs[i], st.proof, st.G, mp) &&
                  !bip374::VerifyProof(st.A, st.B, st.C, st.proof, offs[i], mp), label);
        }
        // Sanity: the untampered statement still verifies, so the rejections
        // above come from the on-curve check, not a broken fixture.
        CHECK(bip374::VerifyProof(st.A, st.B, st.C, st.proof, st.G, mp),
              "[N10] untampered statement still verifies");
    }
}

// [N5] undecodable / infinity encodings through the C ABI.
void test_abi_bad_encodings(ufsecp_ctx* ctx, const Statement& st) {
    (void)std::printf("  [4] C ABI undecodable point encodings\n");
    Bytes33 bad[5];
    bad[0].fill(0x00);                           // all-zero ("infinity")
    bad[1] = st.B33; bad[1][0] = 0x00;           // 0x00 prefix
    bad[2] = st.B33; bad[2][0] = 0x04;           // uncompressed prefix in 33 bytes
    bad[3].fill(0xFF); bad[3][0] = 0x02;         // x = 2^256-1 >= p
    bad[4].fill(0x00); bad[4][0] = 0x02; bad[4][32] = 0x05;  // x = 5: 5^3+7 = 132 is a non-residue mod p
    const std::uint8_t* m = st.has_m ? st.m.data() : nullptr;
    for (int i = 0; i < 5; ++i) {
        char label[160];
        const std::uint8_t* e = bad[i].data();
        (void)std::snprintf(label, sizeof(label), "[N5] verify A bad encoding %d -> BAD_PUBKEY", i);
        CHECK(ufsecp_bip374_dleq_verify(ctx, e, st.B33.data(), st.C33.data(), st.proof.data(), st.G33.data(), m) == UFSECP_ERR_BAD_PUBKEY, label);
        (void)std::snprintf(label, sizeof(label), "[N5] verify B bad encoding %d -> BAD_PUBKEY", i);
        CHECK(ufsecp_bip374_dleq_verify(ctx, st.A33.data(), e, st.C33.data(), st.proof.data(), st.G33.data(), m) == UFSECP_ERR_BAD_PUBKEY, label);
        (void)std::snprintf(label, sizeof(label), "[N5] verify C bad encoding %d -> BAD_PUBKEY", i);
        CHECK(ufsecp_bip374_dleq_verify(ctx, st.A33.data(), st.B33.data(), e, st.proof.data(), st.G33.data(), m) == UFSECP_ERR_BAD_PUBKEY, label);
        (void)std::snprintf(label, sizeof(label), "[N5] verify G bad encoding %d -> BAD_PUBKEY", i);
        CHECK(ufsecp_bip374_dleq_verify(ctx, st.A33.data(), st.B33.data(), st.C33.data(), st.proof.data(), e, m) == UFSECP_ERR_BAD_PUBKEY, label);

        std::uint8_t out[64];
        std::memset(out, 0xA5, sizeof(out));
        int rc = ufsecp_bip374_dleq_prove(ctx, st.a.data(), e, st.r.data(), st.G33.data(), m, out);
        (void)std::snprintf(label, sizeof(label), "[N5] prove B bad encoding %d -> BAD_PUBKEY, zeroed", i);
        CHECK(rc == UFSECP_ERR_BAD_PUBKEY && all_zero(out, 64), label);
        std::memset(out, 0xA5, sizeof(out));
        rc = ufsecp_bip374_dleq_prove(ctx, st.a.data(), st.B33.data(), st.r.data(), e, m, out);
        (void)std::snprintf(label, sizeof(label), "[N5] prove G bad encoding %d -> BAD_PUBKEY, zeroed", i);
        CHECK(rc == UFSECP_ERR_BAD_PUBKEY && all_zero(out, 64), label);
    }
}

// [N6] invalid secret a through the C ABI.
void test_abi_bad_secret(ufsecp_ctx* ctx, const Statement& st) {
    (void)std::printf("  [5] C ABI invalid secret a (fail-closed)\n");
    static const char* const kBad[] = {
        "0000000000000000000000000000000000000000000000000000000000000000",  // a = 0
        "fffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364141",  // a = n
        "fffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364142",  // a = n+1
        "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",  // a = 2^256-1
    };
    for (const char* hx : kBad) {
        Bytes32 a{};
        (void)unhex(hx, a.data(), 32);
        std::uint8_t out[64];
        std::memset(out, 0xA5, sizeof(out));
        int const rc = ufsecp_bip374_dleq_prove(ctx, a.data(), st.B33.data(), st.r.data(),
                                                st.G33.data(), st.has_m ? st.m.data() : nullptr, out);
        char label[160];
        (void)std::snprintf(label, sizeof(label), "[N6] a=%.8s.. -> BAD_KEY (got %d), proof zeroed", hx, rc);
        CHECK(rc == UFSECP_ERR_BAD_KEY && all_zero(out, 64), label);
        bip374::Proof cpp;
        cpp.fill(0xA5);
        (void)std::snprintf(label, sizeof(label), "[N6] a=%.8s.. C++ fails closed (zeroed)", hx);
        CHECK(!bip374::GenerateProof(a, st.B, st.r, st.G, st.has_m ? &st.m : nullptr, cpp) &&
              all_zero(cpp.data(), 64), label);
    }
}

// [N7] NULL arguments.
void test_abi_null_args(ufsecp_ctx* ctx, const Statement& st) {
    (void)std::printf("  [6] C ABI NULL arguments\n");
    const std::uint8_t* a = st.a.data();
    const std::uint8_t* B = st.B33.data();
    const std::uint8_t* r = st.r.data();
    const std::uint8_t* G = st.G33.data();
    const std::uint8_t* m = st.m.data();
    std::uint8_t out[64];
    auto prove = [&](ufsecp_ctx* c, const std::uint8_t* pa, const std::uint8_t* pB,
                     const std::uint8_t* pr, const std::uint8_t* pG) {
        std::memset(out, 0xA5, sizeof(out));
        return ufsecp_bip374_dleq_prove(c, pa, pB, pr, pG, m, out);
    };
    CHECK(prove(nullptr, a, B, r, G) == UFSECP_ERR_NULL_ARG && all_zero(out, 64), "[N7] prove ctx=NULL -> NULL_ARG, zeroed");
    CHECK(prove(ctx, nullptr, B, r, G) == UFSECP_ERR_NULL_ARG && all_zero(out, 64), "[N7] prove secret_a=NULL -> NULL_ARG, zeroed");
    CHECK(prove(ctx, a, nullptr, r, G) == UFSECP_ERR_NULL_ARG && all_zero(out, 64), "[N7] prove B33=NULL -> NULL_ARG, zeroed");
    CHECK(prove(ctx, a, B, nullptr, G) == UFSECP_ERR_NULL_ARG && all_zero(out, 64), "[N7] prove aux_rand=NULL -> NULL_ARG, zeroed");
    CHECK(prove(ctx, a, B, r, nullptr) == UFSECP_ERR_NULL_ARG && all_zero(out, 64), "[N7] prove G33=NULL -> NULL_ARG, zeroed");
    CHECK(ufsecp_bip374_dleq_prove(ctx, a, B, r, G, m, nullptr) == UFSECP_ERR_NULL_ARG, "[N7] prove proof_out=NULL -> NULL_ARG");

    const std::uint8_t* A = st.A33.data();
    const std::uint8_t* C = st.C33.data();
    const std::uint8_t* p = st.proof.data();
    CHECK(ufsecp_bip374_dleq_verify(nullptr, A, B, C, p, G, m) == UFSECP_ERR_NULL_ARG, "[N7] verify ctx=NULL -> NULL_ARG");
    CHECK(ufsecp_bip374_dleq_verify(ctx, nullptr, B, C, p, G, m) == UFSECP_ERR_NULL_ARG, "[N7] verify A33=NULL -> NULL_ARG");
    CHECK(ufsecp_bip374_dleq_verify(ctx, A, nullptr, C, p, G, m) == UFSECP_ERR_NULL_ARG, "[N7] verify B33=NULL -> NULL_ARG");
    CHECK(ufsecp_bip374_dleq_verify(ctx, A, B, nullptr, p, G, m) == UFSECP_ERR_NULL_ARG, "[N7] verify C33=NULL -> NULL_ARG");
    CHECK(ufsecp_bip374_dleq_verify(ctx, A, B, C, nullptr, G, m) == UFSECP_ERR_NULL_ARG, "[N7] verify proof=NULL -> NULL_ARG");
    CHECK(ufsecp_bip374_dleq_verify(ctx, A, B, C, p, nullptr, m) == UFSECP_ERR_NULL_ARG, "[N7] verify G33=NULL -> NULL_ARG");
}

// [N8] proof scalar range.
void test_abi_proof_range(ufsecp_ctx* ctx, const Statement& st) {
    (void)std::printf("  [7] proof scalar range (e, s >= n; e = s = 0)\n");
    static const char kN[] = "fffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364141";
    bip374::Proof p = st.proof;
    (void)unhex(kN, p.data(), 32);
    CHECK(abi_verify(ctx, st, p.data()) == UFSECP_ERR_BAD_INPUT && !cpp_verify(st, p), "[N8] e = n rejected (BAD_INPUT)");
    p = st.proof;
    (void)unhex(kN, p.data() + 32, 32);
    CHECK(abi_verify(ctx, st, p.data()) == UFSECP_ERR_BAD_INPUT && !cpp_verify(st, p), "[N8] s = n rejected (BAD_INPUT)");
    p.fill(0xFF);
    CHECK(abi_verify(ctx, st, p.data()) == UFSECP_ERR_BAD_INPUT && !cpp_verify(st, p), "[N8] e = s = 2^256-1 rejected (BAD_INPUT)");
    // Zero edge: an all-zero proof (e = s = 0) is in range, so it parses, but
    // R1 = 0*G - 0*A is infinity -> VERIFY_FAIL (never accepted, never BAD_INPUT).
    p.fill(0);
    CHECK(ufsecp_bip374_dleq_verify(ctx, st.A33.data(), st.B33.data(), st.C33.data(), p.data(),
                                    st.G33.data(), st.m.data()) == UFSECP_ERR_VERIFY_FAIL &&
          !cpp_verify(st, p), "[N8] zero proof e = s = 0 rejected (R1 infinity, VERIFY_FAIL)");
}

// [N9] C++ vs C ABI parity on derived inputs.
void test_parity(ufsecp_ctx* ctx) {
    (void)std::printf("  [8] C++ vs C ABI parity (generator G and custom G)\n");
    int mismatches = 0, failures = 0;
    for (std::uint32_t i = 0; i < 32; ++i) {
        Scalar a, b, g;
        Bytes32 const a32 = derive32("bip374-parity-a", i);
        Bytes32 const b32 = derive32("bip374-parity-b", i);
        Bytes32 const g32 = derive32("bip374-parity-g", i);
        Bytes32 const r = derive32("bip374-parity-r", i);
        Bytes32 const m = derive32("bip374-parity-m", i);
        if (!Scalar::parse_bytes_strict_nonzero(a32, a) || !Scalar::parse_bytes_strict_nonzero(b32, b) ||
            !Scalar::parse_bytes_strict_nonzero(g32, g)) {
            continue;  // probability ~2^-128 per draw
        }
        Point const G = (i % 2 == 0) ? Point::generator() : Point::generator().scalar_mul(g);
        Point const B = Point::generator().scalar_mul(b);
        Bytes33 const G33 = G.to_compressed();
        Bytes33 const B33 = B.to_compressed();
        Bytes33 const A33 = G.scalar_mul(a).to_compressed();
        Bytes33 const C33 = B.scalar_mul(a).to_compressed();
        bool const use_m = (i % 3) != 0;
        const Bytes32* mp = use_m ? &m : nullptr;

        bip374::Proof cpp{};
        std::uint8_t abi[64];
        bool const ok = bip374::GenerateProof(a32, B, r, G, mp, cpp);
        int const rc = ufsecp_bip374_dleq_prove(ctx, a32.data(), B33.data(), r.data(), G33.data(),
                                                use_m ? m.data() : nullptr, abi);
        if (!ok || rc != UFSECP_OK) { ++failures; continue; }
        if (std::memcmp(cpp.data(), abi, 64) != 0) ++mismatches;
        if (ufsecp_bip374_dleq_verify(ctx, A33.data(), B33.data(), C33.data(), abi, G33.data(),
                                      use_m ? m.data() : nullptr) != UFSECP_OK) ++failures;
        Point const A = G.scalar_mul(a);
        Point const C = B.scalar_mul(a);
        if (!bip374::VerifyProof(A, B, C, cpp, G, mp)) ++failures;

        // Determinism and aux binding.
        bip374::Proof again{};
        (void)bip374::GenerateProof(a32, B, r, G, mp, again);
        if (again != cpp) ++mismatches;
        Bytes32 r2 = r;
        r2[0] ^= 0x80;
        bip374::Proof other{};
        (void)bip374::GenerateProof(a32, B, r2, G, mp, other);
        if (other == cpp) ++mismatches;
    }
    CHECK(failures == 0, "[N9] every derived statement proves and verifies via C++ and ABI");
    CHECK(mismatches == 0, "[N9] C++ and ABI proofs byte-identical; deterministic; aux-bound");
}

} // namespace

int test_bip374_dleq_vectors_run() {
    g_pass = 0;
    g_fail = 0;
    (void)std::printf("\n=== BIP-374 DLEQ proofs: official vectors + negative fixtures ===\n");

    ufsecp_ctx* ctx = nullptr;
    if (ufsecp_ctx_create(&ctx) != UFSECP_OK || ctx == nullptr) {
        (void)std::printf("  [FAIL] ufsecp_ctx_create failed\n");
        return 1;
    }

    test_official_generate(ctx);
    test_official_verify(ctx);

    (void)std::printf("  [3] tamper fixtures (custom G with m; generator G without m)\n");
    Statement st_custom, st_gen_nom;
    CHECK(make_statement(kGenVectors[0], st_custom), "statement from gen row 0 (custom G, m present)");
    CHECK(make_statement(kGenVectors[5], st_gen_nom), "statement from gen row 5 (generator G, m absent)");
    test_tamper(ctx, st_custom, "custom-G");
    test_tamper(ctx, st_gen_nom, "generator-G/no-m");
    test_abi_bad_encodings(ctx, st_custom);
    test_abi_bad_secret(ctx, st_custom);
    test_abi_null_args(ctx, st_custom);
    test_abi_proof_range(ctx, st_custom);
    test_parity(ctx);

    ufsecp_ctx_destroy(ctx);
    (void)std::printf("\n--- BIP-374 DLEQ Summary: %d passed, %d failed ---\n\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

#ifdef STANDALONE_TEST
int main() {
    return test_bip374_dleq_vectors_run();
}
#endif
