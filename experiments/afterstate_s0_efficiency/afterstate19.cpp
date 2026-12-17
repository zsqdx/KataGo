// Exact KataGo V7 Afterstate Transition Library (19x19)
// Calls KataGo's own Board, Rules, BoardHistory, and NNInputs::fillRowV7.
// OpenMP-parallelized with zero per-item heap allocation inside the parallel loop.

#include "game/board.h"
#include "game/boardhistory.h"
#include "game/rules.h"
#include "neuralnet/nninputs.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <random>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr int B_LEN = 19;
constexpr int B_AREA = B_LEN * B_LEN;        // 361
constexpr int PACKED_BYTES = (B_AREA + 7) / 8; // 46
constexpr int NUM_BIN_CH = NNInputs::NUM_FEATURES_SPATIAL_V7; // 22
constexpr int NUM_GLOB_CH = NNInputs::NUM_FEATURES_GLOBAL_V7; // 19
constexpr int ROW_PACKED_BYTES = NUM_BIN_CH * PACKED_BYTES;   // 1012

// Status flag bitmask written to out_flags[i]
constexpr uint8_t FLAG_LEGAL = 1u << 0;
constexpr uint8_t FLAG_CAPTURE = 1u << 1;
constexpr uint8_t FLAG_PASS_FOR_KO = 1u << 2;
constexpr uint8_t FLAG_MULTI_SUICIDE = 1u << 3;
constexpr uint8_t FLAG_ENDED_OR_PHASE = 1u << 4;

std::once_flag g_init_once;

inline bool getPackedBit(const uint8_t* planePacked, int pos) {
  return ((planePacked[pos >> 3] >> (7 - (pos & 7))) & 1u) != 0;
}

// Identical to KataGo's trainingwrite.cpp::packBits (big-endian within each byte).
inline void packBits361(const float* binaryFloats, uint8_t* bits) {
  for(int i = 0; i < 360; i += 8) {
    bits[i >> 3] =
      (uint8_t)((binaryFloats[i + 0] > 0.5f ? 1u : 0u) << 7) |
      (uint8_t)((binaryFloats[i + 1] > 0.5f ? 1u : 0u) << 6) |
      (uint8_t)((binaryFloats[i + 2] > 0.5f ? 1u : 0u) << 5) |
      (uint8_t)((binaryFloats[i + 3] > 0.5f ? 1u : 0u) << 4) |
      (uint8_t)((binaryFloats[i + 4] > 0.5f ? 1u : 0u) << 3) |
      (uint8_t)((binaryFloats[i + 5] > 0.5f ? 1u : 0u) << 2) |
      (uint8_t)((binaryFloats[i + 6] > 0.5f ? 1u : 0u) << 1) |
      (uint8_t)((binaryFloats[i + 7] > 0.5f ? 1u : 0u) << 0);
  }
  bits[45] = (uint8_t)((binaryFloats[360] > 0.5f ? 1u : 0u) << 7);
}

inline bool planeHasAnyBit(const uint8_t* planePacked) {
  for(int b = 0; b < 45; ++b) {
    if(planePacked[b] != 0)
      return true;
  }
  return (planePacked[45] & 0x80u) != 0;
}

inline int countInputHistoryLen(const uint8_t* inBinPacked, const float* inGlob) {
  int k = 0;
  for(int i = 0; i < 5; ++i) {
    bool hasPass = (inGlob[i] > 0.5f);
    bool hasMove = planeHasAnyBit(inBinPacked + (9 + i) * PACKED_BYTES);
    if(hasPass || hasMove)
      k = i + 1;
    else
      break;
  }
  return k;
}

// Reconstruct Board, Rules, BoardHistory, and MiscNNInputParams at state s
// (canonical current player = P_BLACK, opponent = P_WHITE).
inline void reconstructState(
  const uint8_t* inBinPacked,
  const float* inGlob,
  const Board& emptyBoard19,
  Board& board,
  BoardHistory& hist,
  MiscNNInputParams& nnParamsOut,
  int& outEncorePhase
) {
  // 1. Reconstruct Rules from inGlob[5..17]
  Rules rules;
  if(inGlob[6] < 0.5f)
    rules.koRule = Rules::KO_SIMPLE;
  else if(inGlob[7] >= 0.0f)
    rules.koRule = Rules::KO_POSITIONAL;
  else
    rules.koRule = Rules::KO_SITUATIONAL;

  rules.multiStoneSuicideLegal = (inGlob[8] > 0.5f);
  rules.scoringRule = (inGlob[9] > 0.5f) ? Rules::SCORING_TERRITORY : Rules::SCORING_AREA;

  if(inGlob[10] < 0.5f)
    rules.taxRule = Rules::TAX_NONE;
  else if(inGlob[11] < 0.5f)
    rules.taxRule = Rules::TAX_SEKI;
  else
    rules.taxRule = Rules::TAX_ALL;

  int encorePhase = 0;
  if(inGlob[12] >= 0.5f)
    encorePhase = (inGlob[13] >= 0.5f) ? 2 : 1;
  if(encorePhase > 0 && rules.scoringRule != Rules::SCORING_TERRITORY)
    encorePhase = 0;
  outEncorePhase = encorePhase;

  rules.hasButton = (inGlob[17] > 0.5f) && (encorePhase == 0);
  rules.whiteHandicapBonusRule = Rules::WHB_ZERO;
  rules.friendlyPassOk = false;

  // Canonical pla = P_BLACK => currentSelfKomi(P_BLACK, 0.5) = -rules.komi
  // (after clearing whiteBonusScore and whiteHandicapBonusScore to 0).
  const float selfKomiIn = inGlob[5] * 20.0f;
  rules.komi = -selfKomiIn;

  // 2. Reconstruct Board colors (pla = C_BLACK, opp = C_WHITE)
  board = emptyBoard19;
  const uint8_t* pPla = inBinPacked + 1 * PACKED_BYTES;
  const uint8_t* pOpp = inBinPacked + 2 * PACKED_BYTES;
  for(int y = 0; y < B_LEN; ++y) {
    const int rowBase = y * B_LEN;
    for(int x = 0; x < B_LEN; ++x) {
      const int pos = rowBase + x;
      const Loc loc = Location::getLoc(x, y, B_LEN);
      if(getPackedBit(pPla, pos))
        board.colors[loc] = C_BLACK;
      else if(getPackedBit(pOpp, pos))
        board.colors[loc] = C_WHITE;
    }
  }
  board.regenChainsFromColors();

  // In encorePhase == 0, restore simple board.ko_loc from plane 6 (needed so
  // Board::searchIsLadderCapturedAttackerFirst2Libs matches plane 17 bit-for-bit on state s).
  const uint8_t* pKo = inBinPacked + 6 * PACKED_BYTES;
  const bool hasPlane6 = planeHasAnyBit(pKo);
  if(encorePhase == 0 && hasPlane6) {
    Loc prev1Loc = Board::NULL_LOC;
    const uint8_t* pPrev1 = inBinPacked + 9 * PACKED_BYTES;
    if(planeHasAnyBit(pPrev1)) {
      for(int pos = 0; pos < B_AREA; ++pos) {
        if(getPackedBit(pPrev1, pos)) {
          prev1Loc = Location::getLoc(pos % B_LEN, pos / B_LEN, B_LEN);
          break;
        }
      }
    }
    Loc fallbackKoLoc = Board::NULL_LOC;
    Loc exactKoLoc = Board::NULL_LOC;
    for(int y = 0; y < B_LEN; ++y) {
      const int rowBase = y * B_LEN;
      for(int x = 0; x < B_LEN; ++x) {
        const int pos = rowBase + x;
        if(getPackedBit(pKo, pos)) {
          const Loc loc = Location::getLoc(x, y, B_LEN);
          if(board.colors[loc] == C_EMPTY) {
            const Loc capLoc = board.getKoCaptureLoc(loc, P_BLACK);
            if(capLoc != Board::NULL_LOC) {
              if(prev1Loc != Board::NULL_LOC && capLoc == prev1Loc)
                exactKoLoc = loc;
              else if(fallbackKoLoc == Board::NULL_LOC)
                fallbackKoLoc = loc;
            }
          }
        }
      }
    }
    if(exactKoLoc != Board::NULL_LOC)
      board.setSimpleKoLoc(exactKoLoc);
    else if(fallbackKoLoc != Board::NULL_LOC)
      board.setSimpleKoLoc(fallbackKoLoc);
  }

  // 3. Reconstruct BoardHistory (reusing internal vector storage)
  hist.clear(board, P_BLACK, rules, encorePhase);

  // Override clear()'s automatic territory stone-count chill and handicap stage
  // so currentSelfKomi(P_BLACK, 0.5) equals selfKomiIn bit-for-bit.
  hist.scoringState.whiteBonusScore = 0.0f;
  hist.scoringState.handicapStage = BoardHistory::ScoringState::HANDICAP_FINAL;
  hist.whiteHandicapBonusScore = 0.0f;
  hist.scoringState.hasButton = rules.hasButton;

  // Restore pass-would-end-phase state
  hist.consecutiveEndingPasses = (inGlob[14] > 0.5f) ? 1 : 0;

  // Restore remaining ko / superko bans from plane 6
  if(hasPlane6) {
    for(int y = 0; y < B_LEN; ++y) {
      const int rowBase = y * B_LEN;
      for(int x = 0; x < B_LEN; ++x) {
        const int pos = rowBase + x;
        if(getPackedBit(pKo, pos)) {
          const Loc loc = Location::getLoc(x, y, B_LEN);
          if(encorePhase > 0 || loc != board.ko_loc)
            hist.superKoBanned[loc] = true;
        }
      }
    }
  }

  // Restore encore koRecapBlocked (plane 7) and secondEncoreStartColors (planes 20, 21)
  if(encorePhase > 0) {
    const uint8_t* pRecap = inBinPacked + 7 * PACKED_BYTES;
    if(planeHasAnyBit(pRecap)) {
      for(int y = 0; y < B_LEN; ++y) {
        const int rowBase = y * B_LEN;
        for(int x = 0; x < B_LEN; ++x) {
          const int pos = rowBase + x;
          if(getPackedBit(pRecap, pos)) {
            const Loc loc = Location::getLoc(x, y, B_LEN);
            hist.koRecapBlocked[loc] = true;
            hist.koRecapBlockHash ^= Board::ZOBRIST_KO_MARK_HASH[loc][C_BLACK] ^ Board::ZOBRIST_KO_MARK_HASH[loc][C_WHITE];
          }
        }
      }
      if(!hist.koHashHistory.empty())
        hist.koHashHistory[0] ^= hist.koRecapBlockHash;
    }

    if(encorePhase == 2) {
      std::fill(hist.scoringState.secondEncoreStartColors, hist.scoringState.secondEncoreStartColors + Board::MAX_ARR_SIZE, C_EMPTY);
      const uint8_t* pSecPla = inBinPacked + 20 * PACKED_BYTES;
      const uint8_t* pSecOpp = inBinPacked + 21 * PACKED_BYTES;
      for(int y = 0; y < B_LEN; ++y) {
        const int rowBase = y * B_LEN;
        for(int x = 0; x < B_LEN; ++x) {
          const int pos = rowBase + x;
          const Loc loc = Location::getLoc(x, y, B_LEN);
          if(getPackedBit(pSecPla, pos))
            hist.scoringState.secondEncoreStartColors[loc] = C_BLACK;
          else if(getPackedBit(pSecOpp, pos))
            hist.scoringState.secondEncoreStartColors[loc] = C_WHITE;
        }
      }
    }
  }

  // 4. MiscNNInputParams for state s (for s', caller negates playoutDoublingAdvantage)
  nnParamsOut = MiscNNInputParams();
  nnParamsOut.drawEquivalentWinsForWhite = 0.5;
  nnParamsOut.conservativePassAndIsRoot = false;
  nnParamsOut.enablePassingHacks = false;
  nnParamsOut.maxHistory = 1000;
  nnParamsOut.playoutDoublingAdvantage = (inGlob[15] > 0.5f) ? (2.0 * (double)inGlob[16]) : 0.0;
}

inline void stepOne(
  const uint8_t* inBinPacked,
  const float* inGlob,
  int16_t movePos,
  const Board& emptyBoard19,
  Board& board,
  BoardHistory& hist,
  float* rowBinScratch,
  uint8_t* outBinPacked,
  float* outGlob,
  uint8_t& outFlags
) {
  outFlags = 0;
  if(movePos < 0 || movePos > B_AREA) {
    std::memset(outBinPacked, 0, ROW_PACKED_BYTES);
    std::memset(outGlob, 0, NUM_GLOB_CH * sizeof(float));
    return;
  }

  MiscNNInputParams nnParams;
  int oldEncorePhase = 0;
  reconstructState(inBinPacked, inGlob, emptyBoard19, board, hist, nnParams, oldEncorePhase);

  const Loc moveLoc = (movePos == B_AREA)
    ? Board::PASS_LOC
    : Location::getLoc(movePos % B_LEN, movePos / B_LEN, B_LEN);

  if(!hist.isLegal(board, moveLoc, P_BLACK)) {
    std::memset(outBinPacked, 0, ROW_PACKED_BYTES);
    std::memset(outGlob, 0, NUM_GLOB_CH * sizeof(float));
    return;
  }

  uint8_t flags = FLAG_LEGAL;
  const bool isPfk = hist.isPassForKo(board, moveLoc, P_BLACK);
  if(isPfk) {
    flags |= FLAG_PASS_FOR_KO;
  }
  else if(moveLoc != Board::PASS_LOC) {
    if(board.wouldBeCapture(moveLoc, P_BLACK))
      flags |= FLAG_CAPTURE;
    if(board.isSuicide(moveLoc, P_BLACK))
      flags |= FLAG_MULTI_SUICIDE;
  }

  const int kIn = countInputHistoryLen(inBinPacked, inGlob);

  // Execute exact KataGo transition
  hist.makeBoardMoveAssumeLegal(board, moveLoc, P_BLACK, nullptr, false);

  const bool phaseChanged = (hist.encorePhase != oldEncorePhase);
  if(hist.isGameFinished || phaseChanged)
    flags |= FLAG_ENDED_OR_PHASE;
  outFlags = flags;

  // Negate PDA for the opponent (next player P_WHITE)
  nnParams.playoutDoublingAdvantage = -nnParams.playoutDoublingAdvantage;

  // Fill exact V7 features for next player P_WHITE using KataGo's own NNInputs::fillRowV7
  NNInputs::fillRowV7(board, hist, P_WHITE, nnParams, B_LEN, B_LEN, false, rowBinScratch, outGlob);

  // Pack all 22 binary planes into big-endian packed format
  for(int c = 0; c < NUM_BIN_CH; ++c)
    packBits361(rowBinScratch + c * B_AREA, outBinPacked + c * PACKED_BYTES);

  // Patch prior move history (planes 10..13, globals 1..4) and t-2 ladders (plane 16)
  // ONLY when history was NOT wiped/capped by phase transition, game finish, or illegal move.
  const bool carryHistory =
    !hist.isGameFinished &&
    !hist.isPastNormalPhaseEnd &&
    !phaseChanged &&
    hist.numApproxValidTurnsThisPhase >= 1 &&
    hist.numConsecValidTurnsThisGame >= 1;

  if(carryHistory && kIn > 0) {
    const int carry = std::min(4, kIn);
    for(int j = 0; j < carry; ++j) {
      std::memcpy(
        outBinPacked + (10 + j) * PACKED_BYTES,
        inBinPacked + (9 + j) * PACKED_BYTES,
        PACKED_BYTES
      );
      outGlob[1 + j] = inGlob[j];
    }
    // Since kIn >= 1 and carryHistory is true, K_out = min(5, kIn + 1) >= 2.
    // prevPrevBoard(s') == prevBoard(s), whose ladders are already in inBinPacked[15].
    std::memcpy(
      outBinPacked + 16 * PACKED_BYTES,
      inBinPacked + 15 * PACKED_BYTES,
      PACKED_BYTES
    );
  }
}

inline int countByteBitDiffs(const uint8_t* a, const uint8_t* b) {
  int diffs = 0;
  for(int i = 0; i < 45; ++i)
    diffs += __builtin_popcount((unsigned int)(a[i] ^ b[i]));
  diffs += __builtin_popcount((unsigned int)((a[45] ^ b[45]) & 0x80u));
  return diffs;
}

} // namespace

extern "C" {

void afterstate_init() {
  std::call_once(g_init_once, []() {
    Board::initHash();
    ScoreValue::initTables();
  });
}

void afterstate_step_batch(
  int n,
  const uint8_t* in_bin_packed,
  const float* in_glob,
  const int16_t* moves,
  uint8_t* out_bin_packed,
  float* out_glob,
  uint8_t* out_flags,
  int num_threads
) {
  afterstate_init();
  if(n <= 0)
    return;

  const Board emptyBoard19(B_LEN, B_LEN);

#ifdef _OPENMP
  int threads = num_threads > 0 ? num_threads : omp_get_max_threads();
  if(threads > n)
    threads = n;
  if(threads < 1)
    threads = 1;
#pragma omp parallel num_threads(threads)
#endif
  {
    Board board(B_LEN, B_LEN);
    BoardHistory hist;
    float rowBinScratch[NUM_BIN_CH * B_AREA];

#ifdef _OPENMP
#pragma omp for schedule(guided, 64)
#endif
    for(int i = 0; i < n; ++i) {
      uint8_t f = 0;
      stepOne(
        in_bin_packed + (size_t)i * ROW_PACKED_BYTES,
        in_glob + (size_t)i * NUM_GLOB_CH,
        moves[i],
        emptyBoard19,
        board,
        hist,
        rowBinScratch,
        out_bin_packed + (size_t)i * ROW_PACKED_BYTES,
        out_glob + (size_t)i * NUM_GLOB_CH,
        f
      );
      if(out_flags != nullptr)
        out_flags[i] = f;
    }
  }
}

// Reconstruct state s WITHOUT playing a move and call fillRowV7(s) to check
// self-consistency of reconstructed Board/Rules/BoardHistory against raw input rows
// on planes 0..5, 6, 7, 14, 17, 18, 19, 20, 21 and globals 5..18.
void afterstate_reconstruct_check_batch(
  int n,
  const uint8_t* in_bin_packed,
  const float* in_glob,
  int64_t* out_plane_bit_diffs, // [22]
  double* out_glob_max_diffs,   // [19]
  int num_threads
) {
  afterstate_init();
  std::memset(out_plane_bit_diffs, 0, NUM_BIN_CH * sizeof(int64_t));
  for(int j = 0; j < NUM_GLOB_CH; ++j)
    out_glob_max_diffs[j] = 0.0;
  if(n <= 0)
    return;

  const Board emptyBoard19(B_LEN, B_LEN);

#ifdef _OPENMP
  int threads = num_threads > 0 ? num_threads : omp_get_max_threads();
  if(threads > n) threads = n;
  if(threads < 1) threads = 1;
#pragma omp parallel num_threads(threads)
#endif
  {
    Board board(B_LEN, B_LEN);
    BoardHistory hist;
    float rowBinScratch[NUM_BIN_CH * B_AREA];
    float rowGlobScratch[NUM_GLOB_CH];
    uint8_t reconPacked[ROW_PACKED_BYTES];
    int64_t localPlaneDiffs[NUM_BIN_CH] = {0};
    double localGlobMax[NUM_GLOB_CH] = {0.0};

#ifdef _OPENMP
#pragma omp for schedule(guided, 64)
#endif
    for(int i = 0; i < n; ++i) {
      const uint8_t* inBin = in_bin_packed + (size_t)i * ROW_PACKED_BYTES;
      const float* inG = in_glob + (size_t)i * NUM_GLOB_CH;
      MiscNNInputParams nnParams;
      int encorePhase = 0;
      reconstructState(inBin, inG, emptyBoard19, board, hist, nnParams, encorePhase);

      NNInputs::fillRowV7(board, hist, P_BLACK, nnParams, B_LEN, B_LEN, false, rowBinScratch, rowGlobScratch);
      for(int c = 0; c < NUM_BIN_CH; ++c) {
        packBits361(rowBinScratch + c * B_AREA, reconPacked + c * PACKED_BYTES);
        localPlaneDiffs[c] += countByteBitDiffs(inBin + c * PACKED_BYTES, reconPacked + c * PACKED_BYTES);
      }
      for(int j = 0; j < NUM_GLOB_CH; ++j) {
        double d = std::fabs((double)inG[j] - (double)rowGlobScratch[j]);
        if(d > localGlobMax[j])
          localGlobMax[j] = d;
      }
    }

#ifdef _OPENMP
#pragma omp critical
#endif
    {
      for(int c = 0; c < NUM_BIN_CH; ++c)
        out_plane_bit_diffs[c] += localPlaneDiffs[c];
      for(int j = 0; j < NUM_GLOB_CH; ++j)
        if(localGlobMax[j] > out_glob_max_diffs[j])
          out_glob_max_diffs[j] = localGlobMax[j];
    }
  }
}

// Exhaustive C++ gold-standard multi-move trajectory parity self-test.
// Plays `num_games` real KataGo BoardHistory games spanning all rulesets
// (Area/Territory, Tax None/Seki/All, Ko Simple/Positional/Situational,
// Suicide Off/On, Button Off/On, PDA Off/On, fractional/int/half-int komi,
// Encore 0/1/2, pass-for-ko, captures, kos, multi-stone suicides, game-end passes).
//
// out_int_stats layout (length 64):
//   [0]  total_transitions
//   [1]  illegal_pred_count (should be 0)
//   [2..23] bit_mismatch_count for planes 0..21 (total)
//   [24] plane6_unobservable_superko_or_encore_only_diffs (subset of [8])
//   [25] plane6_unexpected_diffs (should be 0!)
//   [26] g14_unobservable_spightlike_diffs
//   [27] g14_unexpected_diffs (should be 0!)
//   [28] g_other_gt_1e5_diffs (any global diff > 1e-5 excluding unobservable g14; should be 0!)
//   [29] count_captures
//   [30] count_simple_ko_created
//   [31] count_multi_suicide
//   [32] count_button_pass
//   [33] count_territory_chill
//   [34] count_encore1_moves
//   [35] count_encore2_moves
//   [36] count_pass_for_ko
//   [37] count_phase_transitions
//   [38] count_game_end_passes
//   [39] count_pda_transitions
//   [40] count_area_rules
//   [41] count_territory_rules
//   [42] count_tax_seki
//   [43] count_tax_all
//   [44] count_ladders_active_out
//   [45] count_area_active_out
//   [46] count_early_history_lt5
//   [47] count_noresult_cycles
//
// out_glob_max_diffs layout (length 19):
//   max |g_pred[j] - g_gold[j]| across all transitions (excluding unobservable g14 spightlike diffs).
void afterstate_selftest_trajectories(
  int num_games,
  int seed,
  int64_t* out_int_stats,     // [64]
  double* out_glob_max_diffs, // [19]
  int num_threads
) {
  afterstate_init();
  std::memset(out_int_stats, 0, 64 * sizeof(int64_t));
  for(int j = 0; j < NUM_GLOB_CH; ++j)
    out_glob_max_diffs[j] = 0.0;

  const Board emptyBoard19(B_LEN, B_LEN);

#ifdef _OPENMP
  int threads = num_threads > 0 ? num_threads : omp_get_max_threads();
  if(threads > num_games) threads = num_games;
  if(threads < 1) threads = 1;
#pragma omp parallel num_threads(threads)
#endif
  {
    int64_t st[64] = {0};
    double gmax[NUM_GLOB_CH] = {0.0};

    Board stepBoard(B_LEN, B_LEN);
    BoardHistory stepHist;
    float rowBinGold0[NUM_BIN_CH * B_AREA];
    float rowBinGold1[NUM_BIN_CH * B_AREA];
    float rowBinScratch[NUM_BIN_CH * B_AREA];
    float rowGlobGold0[NUM_GLOB_CH];
    float rowGlobGold1[NUM_GLOB_CH];
    float rowGlobPred[NUM_GLOB_CH];
    uint8_t packed0[ROW_PACKED_BYTES];
    uint8_t packedGold1[ROW_PACKED_BYTES];
    uint8_t packedPred1[ROW_PACKED_BYTES];

    std::vector<int16_t> legalMoves;
    std::vector<int16_t> tacticalMoves;
    std::vector<int16_t> pfkMoves;
    std::vector<int16_t> suicideMoves;
    legalMoves.reserve(B_AREA + 1);
    tacticalMoves.reserve(B_AREA);
    pfkMoves.reserve(16);
    suicideMoves.reserve(32);

#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
    for(int g = 0; g < num_games; ++g) {
      std::mt19937_64 rng((uint64_t)seed * 6364136223846793005ULL + (uint64_t)g * 1442695040888963407ULL + 17ULL);

      // Systematically cover all ruleset combinations
      Rules rules;
      const int koModes[3] = {Rules::KO_SIMPLE, Rules::KO_POSITIONAL, Rules::KO_SITUATIONAL};
      const int taxModes[3] = {Rules::TAX_NONE, Rules::TAX_SEKI, Rules::TAX_ALL};
      rules.koRule = koModes[g % 3];
      rules.scoringRule = ((g / 3) % 2 == 0) ? Rules::SCORING_AREA : Rules::SCORING_TERRITORY;
      rules.taxRule = taxModes[(g / 6) % 3];
      rules.multiStoneSuicideLegal = ((g / 18) % 2 == 1);
      rules.hasButton = (rules.scoringRule == Rules::SCORING_AREA) && ((g / 36) % 2 == 1);
      rules.whiteHandicapBonusRule = Rules::WHB_ZERO;
      rules.friendlyPassOk = false;

      // Diverse komi values: half-int, int, negative, large
      const float komis[8] = {7.5f, 6.5f, 7.0f, 0.5f, 0.0f, -5.5f, 8.0f, 5.5f};
      rules.komi = komis[(g / 72) % 8];

      // Occasional non-0.5 drawEquivalentWinsForWhite and PDA
      double drawEq = ((g % 11) == 0) ? 0.75 : 0.5;
      double basePda = 0.0;
      if((g % 5) == 0) {
        const double pdas[4] = {-1.5, -0.5, 0.5, 1.25};
        basePda = pdas[(g / 5) % 4];
      }

      Board board(B_LEN, B_LEN);
      // Seed half the games with dense midgame/endgame tactical clusters on a smaller corner region
      // so kos, ladders, multi-stone suicides, captures, and pass-alive areas happen abundantly!
      bool denseCorner = ((g % 3) != 0);
      Player pla = P_BLACK;
      BoardHistory hist(board, pla, rules, 0, BoardHistoryModes());

      const int maxPlies = denseCorner ? 110 : 80;
      for(int ply = 0; ply < maxPlies && !hist.isGameFinished; ++ply) {
        MiscNNInputParams params0;
        params0.drawEquivalentWinsForWhite = drawEq;
        params0.playoutDoublingAdvantage = (pla == P_BLACK) ? basePda : -basePda;

        // Gold features at state t
        NNInputs::fillRowV7(board, hist, pla, params0, B_LEN, B_LEN, false, rowBinGold0, rowGlobGold0);
        for(int c = 0; c < NUM_BIN_CH; ++c)
          packBits361(rowBinGold0 + c * B_AREA, packed0 + c * PACKED_BYTES);

        // Gather candidate legal moves, biasing toward tactical moves (captures, kos, suicides, pfk, passes)
        legalMoves.clear();
        tacticalMoves.clear();
        pfkMoves.clear();
        suicideMoves.clear();

        const int minCoord = denseCorner ? 0 : 0;
        const int maxCoord = denseCorner ? 9 : 19; // dense 9x9 corner forces tons of kos, ladders, suicides!
        for(int y = minCoord; y < maxCoord; ++y) {
          for(int x = minCoord; x < maxCoord; ++x) {
            const Loc loc = Location::getLoc(x, y, B_LEN);
            if(!hist.isLegal(board, loc, pla))
              continue;
            const int16_t m = (int16_t)(y * B_LEN + x);
            legalMoves.push_back(m);
            if(hist.isPassForKo(board, loc, pla)) {
              pfkMoves.push_back(m);
            }
            else if(board.isSuicide(loc, pla)) {
              suicideMoves.push_back(m);
            }
            else if(board.wouldBeCapture(loc, pla) || board.wouldBeKoCapture(loc, pla)) {
              tacticalMoves.push_back(m);
            }
          }
        }
        legalMoves.push_back((int16_t)B_AREA); // PASS is always legal

        int16_t movePos = (int16_t)B_AREA;
        const uint64_t r = rng() % 100;
        // Force frequent encore transitions on territory games & game-end passes late in game
        const bool wantPhasePass =
          (rules.scoringRule == Rules::SCORING_TERRITORY &&
           ((hist.encorePhase == 0 && ply >= 45 && ply <= 50) ||
            (hist.encorePhase == 1 && ply >= 70 && ply <= 75))) ||
          (ply >= maxPlies - 3);
        const bool wantButtonPass = (hist.scoringState.hasButton && ply == 12);

        if(!pfkMoves.empty() && r < 75) {
          movePos = pfkMoves[rng() % pfkMoves.size()];
        }
        else if(!suicideMoves.empty() && r < 60) {
          movePos = suicideMoves[rng() % suicideMoves.size()];
        }
        else if(wantButtonPass || (wantPhasePass && r < 80)) {
          movePos = (int16_t)B_AREA;
        }
        else if(!tacticalMoves.empty() && r < 45) {
          movePos = tacticalMoves[rng() % tacticalMoves.size()];
        }
        else if(r < 4) {
          movePos = (int16_t)B_AREA;
        }
        else {
          movePos = legalMoves[rng() % legalMoves.size()];
        }

        const Loc moveLoc = (movePos == B_AREA)
          ? Board::PASS_LOC
          : Location::getLoc(movePos % B_LEN, movePos / B_LEN, B_LEN);

        // Record pre-move edge-case stats
        const int oldEncore = hist.encorePhase;
        const bool hadButton = hist.scoringState.hasButton;
        const bool wasPfk = hist.isPassForKo(board, moveLoc, pla);
        const bool wasSui = (moveLoc != Board::PASS_LOC && !wasPfk && board.isSuicide(moveLoc, pla));
        const bool wasCap = (moveLoc != Board::PASS_LOC && !wasPfk && board.wouldBeCapture(moveLoc, pla));
        const int kIn = countInputHistoryLen(packed0, rowGlobGold0);

        // Save board_t for distinguishing 2-ply vs >2-ply superko
        const Board boardBefore = board;

        // Play move in gold KataGo engine
        hist.makeBoardMoveAssumeLegal(board, moveLoc, pla, nullptr, false);
        const Player nextPla = getOpp(pla);

        MiscNNInputParams params1;
        params1.drawEquivalentWinsForWhite = drawEq;
        params1.playoutDoublingAdvantage = (nextPla == P_BLACK) ? basePda : -basePda;

        // Gold features at state t+1
        NNInputs::fillRowV7(board, hist, nextPla, params1, B_LEN, B_LEN, false, rowBinGold1, rowGlobGold1);
        for(int c = 0; c < NUM_BIN_CH; ++c)
          packBits361(rowBinGold1 + c * B_AREA, packedGold1 + c * PACKED_BYTES);

        // Predicted features from our standalone V7 transition stepOne(packed0, rowGlobGold0, movePos)
        uint8_t predFlags = 0;
        stepOne(
          packed0, rowGlobGold0, movePos,
          emptyBoard19, stepBoard, stepHist, rowBinScratch,
          packedPred1, rowGlobPred, predFlags
        );

        // Compare gold vs pred!
        st[0] += 1;
        if((predFlags & FLAG_LEGAL) == 0)
          st[1] += 1;

        for(int c = 0; c < NUM_BIN_CH; ++c) {
          const int diffs = countByteBitDiffs(
            packedPred1 + c * PACKED_BYTES,
            packedGold1 + c * PACKED_BYTES
          );
          st[2 + c] += diffs;

          if(c == 6 && diffs > 0) {
            // Check every differing bit in plane 6: is it solely an unobservable >2-ply superko
            // or prior-encore ko capture?
            for(int pos = 0; pos < B_AREA; ++pos) {
              bool bPred = getPackedBit(packedPred1 + 6 * PACKED_BYTES, pos);
              bool bGold = getPackedBit(packedGold1 + 6 * PACKED_BYTES, pos);
              if(bPred != bGold) {
                Loc loc = Location::getLoc(pos % B_LEN, pos / B_LEN, B_LEN);
                bool unobservable = false;
                if(bGold && !bPred) {
                  if(hist.encorePhase == 0) {
                    // Gold banned it via superKoBanned (not simple ko_loc) from a board older than boardBefore
                    if(hist.superKoBanned[loc] && loc != board.ko_loc) {
                      // Verify board after nextPla plays loc is NOT equal to boardBefore
                      Hash128 hAfter = board.getPosHashAfterMove(loc, nextPla);
                      if(hAfter != boardBefore.pos_hash)
                        unobservable = true;
                    }
                  }
                  else {
                    // Encore > 0: prior koCapturesInEncore from an earlier move in this encore phase
                    if(hist.superKoBanned[loc])
                      unobservable = true;
                  }
                }
                if(unobservable)
                  st[24] += 1;
                else
                  st[25] += 1;
              }
            }
          }
        }

        // Compare all 19 global channels
        for(int j = 0; j < NUM_GLOB_CH; ++j) {
          const double d = std::fabs((double)rowGlobPred[j] - (double)rowGlobGold1[j]);
          if(j == 14 && d > 0.5) {
            // Check if gold's passWouldEndPhase came purely from an unobservable earlier pass hash (spightlike)
            bool unobsSpight = (rowGlobGold1[14] > 0.5f && rowGlobPred[14] < 0.5f && hist.consecutiveEndingPasses < 1);
            if(unobsSpight) {
              st[26] += 1;
              continue;
            }
            else {
              st[27] += 1;
            }
          }
          if(d > gmax[j])
            gmax[j] = d;
          if(d > 1e-5)
            st[28] += 1;
        }

        // Accumulate coverage stats
        if(wasCap) st[29] += 1;
        if(hist.encorePhase == 0 && board.ko_loc != Board::NULL_LOC) st[30] += 1;
        if(wasSui) st[31] += 1;
        if(hadButton && moveLoc == Board::PASS_LOC) st[32] += 1;
        if(rules.scoringRule == Rules::SCORING_TERRITORY && oldEncore <= 1 && moveLoc != Board::PASS_LOC && !wasPfk) st[33] += 1;
        if(oldEncore == 1) st[34] += 1;
        if(oldEncore == 2) st[35] += 1;
        if(wasPfk) st[36] += 1;
        if(hist.encorePhase != oldEncore) st[37] += 1;
        if(hist.isGameFinished && moveLoc == Board::PASS_LOC) st[38] += 1;
        if(basePda != 0.0) st[39] += 1;
        if(rules.scoringRule == Rules::SCORING_AREA) st[40] += 1;
        else st[41] += 1;
        if(rules.taxRule == Rules::TAX_SEKI) st[42] += 1;
        else if(rules.taxRule == Rules::TAX_ALL) st[43] += 1;
        if(planeHasAnyBit(packedGold1 + 14 * PACKED_BYTES)) st[44] += 1;
        if(planeHasAnyBit(packedGold1 + 18 * PACKED_BYTES) || planeHasAnyBit(packedGold1 + 19 * PACKED_BYTES)) st[45] += 1;
        if(kIn < 5) st[46] += 1;
        if(hist.isNoResult) st[47] += 1;

        pla = nextPla;
      }
    }

#ifdef _OPENMP
#pragma omp critical
#endif
    {
      for(int k = 0; k < 64; ++k)
        out_int_stats[k] += st[k];
      for(int j = 0; j < NUM_GLOB_CH; ++j)
        if(gmax[j] > out_glob_max_diffs[j])
          out_glob_max_diffs[j] = gmax[j];
    }
  }
}

} // extern "C"
