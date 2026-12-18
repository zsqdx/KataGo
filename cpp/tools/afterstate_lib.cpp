// Exact KataGo V7 Afterstate Transition Library (all board sizes 2..19 x 2..19)
// Calls KataGo's own Board, Rules, BoardHistory (including v1.19+ BoardHistoryModes),
// and NNInputs::fillRowV7. OpenMP-parallelized on Linux with zero per-row heap alloc.

#include "game/board.h"
#include "game/boardhistory.h"
#include "game/rules.h"
#include "neuralnet/nninputs.h"
#include "core/rand.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

constexpr int B_LEN = 19;
constexpr int B_AREA = B_LEN * B_LEN;          // 361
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

// Infer top-left aligned [0..ySize) x [0..xSize) board rectangle from plane 0.
// Returns false if the on-board mask is empty, < 2x2, or non-rectangular.
inline bool inferBoardSize(const uint8_t* plane0Packed, int& xSize, int& ySize) {
  int xs = 0;
  while(xs < B_LEN && getPackedBit(plane0Packed, xs))
    ++xs;
  int ys = 0;
  while(ys < B_LEN && getPackedBit(plane0Packed, ys * B_LEN))
    ++ys;
  if(xs < 2 || ys < 2)
    return false;
  for(int y = 0; y < B_LEN; ++y) {
    const int rowBase = y * B_LEN;
    for(int x = 0; x < B_LEN; ++x) {
      const bool expect = (x < xs && y < ys);
      if(getPackedBit(plane0Packed, rowBase + x) != expect)
        return false;
    }
  }
  xSize = xs;
  ySize = ys;
  return true;
}

// Reconstruct Board, Rules, BoardHistory, and MiscNNInputParams at state s
// (canonical current player = P_BLACK, opponent = P_WHITE).
inline void reconstructState(
  const uint8_t* inBinPacked,
  const float* inGlob,
  uint8_t modeBits,
  int xSize,
  int ySize,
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
  const float selfKomiIn = inGlob[5] * 20.0f;
  rules.komi = -selfKomiIn;

  // 2. Reconstruct Board colors (pla = C_BLACK, opp = C_WHITE)
  board = Board(xSize, ySize);
  const uint8_t* pPla = inBinPacked + 1 * PACKED_BYTES;
  const uint8_t* pOpp = inBinPacked + 2 * PACKED_BYTES;
  for(int y = 0; y < ySize; ++y) {
    const int rowBase = y * B_LEN;
    for(int x = 0; x < xSize; ++x) {
      const int pos = rowBase + x;
      const Loc loc = Location::getLoc(x, y, xSize);
      if(getPackedBit(pPla, pos))
        board.colors[loc] = C_BLACK;
      else if(getPackedBit(pOpp, pos))
        board.colors[loc] = C_WHITE;
    }
  }
  board.regenChainsFromColors();

  // In encorePhase == 0, restore simple board.ko_loc from plane 6 (disambiguated by prev1Loc).
  const uint8_t* pKo = inBinPacked + 6 * PACKED_BYTES;
  const bool hasPlane6 = planeHasAnyBit(pKo);
  if(encorePhase == 0 && hasPlane6) {
    Loc prev1Loc = Board::NULL_LOC;
    const uint8_t* pPrev1 = inBinPacked + 9 * PACKED_BYTES;
    if(planeHasAnyBit(pPrev1)) {
      for(int y = 0; y < ySize && prev1Loc == Board::NULL_LOC; ++y) {
        const int rowBase = y * B_LEN;
        for(int x = 0; x < xSize; ++x) {
          if(getPackedBit(pPrev1, rowBase + x)) {
            prev1Loc = Location::getLoc(x, y, xSize);
            break;
          }
        }
      }
    }
    Loc fallbackKoLoc = Board::NULL_LOC;
    Loc exactKoLoc = Board::NULL_LOC;
    for(int y = 0; y < ySize; ++y) {
      const int rowBase = y * B_LEN;
      for(int x = 0; x < xSize; ++x) {
        const int pos = rowBase + x;
        if(getPackedBit(pKo, pos)) {
          const Loc loc = Location::getLoc(x, y, xSize);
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

  // 3. Reconstruct BoardHistory with exact v1.19+ BoardHistoryModes (preserved across clear()).
  BoardHistoryModes modes(
    (modeBits & 1u) != 0,
    (modeBits & 2u) != 0
  );
  hist.setModes(modes);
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
    for(int y = 0; y < ySize; ++y) {
      const int rowBase = y * B_LEN;
      for(int x = 0; x < xSize; ++x) {
        const int pos = rowBase + x;
        if(getPackedBit(pKo, pos)) {
          const Loc loc = Location::getLoc(x, y, xSize);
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
      for(int y = 0; y < ySize; ++y) {
        const int rowBase = y * B_LEN;
        for(int x = 0; x < xSize; ++x) {
          const int pos = rowBase + x;
          if(getPackedBit(pRecap, pos)) {
            const Loc loc = Location::getLoc(x, y, xSize);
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
      for(int y = 0; y < ySize; ++y) {
        const int rowBase = y * B_LEN;
        for(int x = 0; x < xSize; ++x) {
          const int pos = rowBase + x;
          const Loc loc = Location::getLoc(x, y, xSize);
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
  uint8_t modeBits,
  int16_t movePos,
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

  int xSize = 0, ySize = 0;
  if(!inferBoardSize(inBinPacked, xSize, ySize)) {
    std::memset(outBinPacked, 0, ROW_PACKED_BYTES);
    std::memset(outGlob, 0, NUM_GLOB_CH * sizeof(float));
    return;
  }

  Loc moveLoc = Board::PASS_LOC;
  if(movePos < B_AREA) {
    const int mx = movePos % B_LEN;
    const int my = movePos / B_LEN;
    if(mx >= xSize || my >= ySize) {
      std::memset(outBinPacked, 0, ROW_PACKED_BYTES);
      std::memset(outGlob, 0, NUM_GLOB_CH * sizeof(float));
      return;
    }
    moveLoc = Location::getLoc(mx, my, xSize);
  }

  MiscNNInputParams nnParams;
  int oldEncorePhase = 0;
  reconstructState(inBinPacked, inGlob, modeBits, xSize, ySize, board, hist, nnParams, oldEncorePhase);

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

  // Fill exact V7 features for next player P_WHITE into top-left aligned 19x19 tensor
  NNInputs::fillRowV7(board, hist, P_WHITE, nnParams, B_LEN, B_LEN, false, rowBinScratch, outGlob);

  for(int c = 0; c < NUM_BIN_CH; ++c)
    packBits361(rowBinScratch + c * B_AREA, outBinPacked + c * PACKED_BYTES);

  // Patch prior move history (planes 10..13, globals 1..4) and t-2 ladders (plane 16)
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

void katago_afterstate_init() {
  std::call_once(g_init_once, []() {
    Board::initHash();
    ScoreValue::initTables();
  });
}

void katago_afterstate_step_batch(
  int n,
  const uint8_t* in_bin_packed,
  const float* in_glob,
  const uint8_t* in_modes,
  const int16_t* moves,
  uint8_t* out_bin_packed,
  float* out_glob,
  uint8_t* out_flags,
  int num_threads
) {
  katago_afterstate_init();
  if(n <= 0)
    return;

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
      const uint8_t modeBits = (in_modes != nullptr) ? in_modes[i] : 0u;
      stepOne(
        in_bin_packed + (size_t)i * ROW_PACKED_BYTES,
        in_glob + (size_t)i * NUM_GLOB_CH,
        modeBits,
        moves[i],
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

// Self-test on simulated games of arbitrary size (2..19 x 2..19) and BoardHistoryModes.
// out_stats[0] = total steps tested
// out_stats[1] = illegal step count
// out_stats[2] = unexpected spatial bit diffs (excluding unobservable >2-ply superko on plane 6)
// out_stats[3] = unexpected global diffs (>1e-5, excluding unobservable spight pass hash on glob 14)
void katago_afterstate_selftest_rect(
  int num_games,
  int x_size,
  int y_size,
  uint8_t mode_bits,
  int64_t* out_stats,
  double* out_max_glob_diff
) {
  katago_afterstate_init();
  for(int i = 0; i < 4; ++i)
    out_stats[i] = 0;
  *out_max_glob_diff = 0.0;

  BoardHistoryModes modes((mode_bits & 1u) != 0, (mode_bits & 2u) != 0);
  Rand rand(12345ULL + (uint64_t)x_size * 131ULL + (uint64_t)y_size * 17ULL + mode_bits);

  float rowBinGold0[NUM_BIN_CH * B_AREA];
  float rowGlobGold0[NUM_GLOB_CH];
  float rowBinGold1[NUM_BIN_CH * B_AREA];
  float rowGlobGold1[NUM_GLOB_CH];
  float rowBinScratch[NUM_BIN_CH * B_AREA];
  float rowGlobPred[NUM_GLOB_CH];
  uint8_t packed0[ROW_PACKED_BYTES];
  uint8_t packedGold1[ROW_PACKED_BYTES];
  uint8_t packedPred1[ROW_PACKED_BYTES];

  Board stepBoard(x_size, y_size);
  BoardHistory stepHist;

  for(int g = 0; g < num_games; ++g) {
    Rules rules;
    rules.koRule = (g % 3 == 0) ? Rules::KO_SIMPLE : ((g % 3 == 1) ? Rules::KO_POSITIONAL : Rules::KO_SITUATIONAL);
    rules.scoringRule = (g % 2 == 0) ? Rules::SCORING_AREA : Rules::SCORING_TERRITORY;
    rules.taxRule = (g % 5 == 0) ? Rules::TAX_SEKI : ((g % 5 == 1) ? Rules::TAX_ALL : Rules::TAX_NONE);
    rules.multiStoneSuicideLegal = ((g / 2) % 2 == 0);
    rules.hasButton = (rules.scoringRule == Rules::SCORING_AREA) && ((g % 4) == 0);
    rules.komi = (rules.scoringRule == Rules::SCORING_AREA) ? 7.5f : 6.5f;

    Board board(x_size, y_size);
    BoardHistory hist(board, P_BLACK, rules, 0, modes);
    Player pla = P_BLACK;
    const double basePda = (g % 3 == 0) ? 0.5 : 0.0;

    std::vector<Loc> legalMoves;
    const int maxPlies = std::min(160, x_size * y_size + 20);
    for(int ply = 0; ply < maxPlies && !hist.isGameFinished; ++ply) {
      legalMoves.clear();
      for(int y = 0; y < y_size; ++y) {
        for(int x = 0; x < x_size; ++x) {
          Loc loc = Location::getLoc(x, y, x_size);
          if(hist.isLegal(board, loc, pla))
            legalMoves.push_back(loc);
        }
      }
      legalMoves.push_back(Board::PASS_LOC);
      Loc moveLoc = (legalMoves.size() > 1 && rand.nextUInt(20) != 0)
        ? legalMoves[rand.nextUInt((uint32_t)(legalMoves.size() - 1))]
        : Board::PASS_LOC;

      MiscNNInputParams params0;
      params0.drawEquivalentWinsForWhite = 0.5;
      params0.playoutDoublingAdvantage = (pla == P_BLACK) ? basePda : -basePda;
      NNInputs::fillRowV7(board, hist, pla, params0, B_LEN, B_LEN, false, rowBinGold0, rowGlobGold0);
      for(int c = 0; c < NUM_BIN_CH; ++c)
        packBits361(rowBinGold0 + c * B_AREA, packed0 + c * PACKED_BYTES);

      const int16_t movePos = (moveLoc == Board::PASS_LOC)
        ? (int16_t)B_AREA
        : (int16_t)(Location::getY(moveLoc, x_size) * B_LEN + Location::getX(moveLoc, x_size));

      Board boardBefore = board;
      hist.makeBoardMoveAssumeLegal(board, moveLoc, pla, nullptr, false);
      Player nextPla = getOpp(pla);

      MiscNNInputParams params1;
      params1.drawEquivalentWinsForWhite = 0.5;
      params1.playoutDoublingAdvantage = (nextPla == P_BLACK) ? basePda : -basePda;
      NNInputs::fillRowV7(board, hist, nextPla, params1, B_LEN, B_LEN, false, rowBinGold1, rowGlobGold1);
      for(int c = 0; c < NUM_BIN_CH; ++c)
        packBits361(rowBinGold1 + c * B_AREA, packedGold1 + c * PACKED_BYTES);

      uint8_t predFlags = 0;
      stepOne(
        packed0, rowGlobGold0, mode_bits, movePos,
        stepBoard, stepHist, rowBinScratch,
        packedPred1, rowGlobPred, predFlags
      );

      out_stats[0] += 1;
      if((predFlags & FLAG_LEGAL) == 0)
        out_stats[1] += 1;

      for(int c = 0; c < NUM_BIN_CH; ++c) {
        const int diffs = countByteBitDiffs(
          packedPred1 + c * PACKED_BYTES,
          packedGold1 + c * PACKED_BYTES
        );
        if(diffs > 0) {
          if(c == 6) {
            for(int y = 0; y < y_size; ++y) {
              for(int x = 0; x < x_size; ++x) {
                const int pos = y * B_LEN + x;
                bool bPred = getPackedBit(packedPred1 + 6 * PACKED_BYTES, pos);
                bool bGold = getPackedBit(packedGold1 + 6 * PACKED_BYTES, pos);
                if(bPred != bGold) {
                  Loc loc = Location::getLoc(x, y, x_size);
                  bool unobs = false;
                  if(bGold && !bPred) {
                    if(hist.encorePhase == 0) {
                      if(hist.superKoBanned[loc] && loc != board.ko_loc) {
                        Hash128 hAfter = board.getPosHashAfterMove(loc, nextPla);
                        if(hAfter != boardBefore.pos_hash)
                          unobs = true;
                      }
                    }
                    else if(hist.superKoBanned[loc]) {
                      unobs = true;
                    }
                  }
                  if(!unobs)
                    out_stats[2] += 1;
                }
              }
            }
          }
          else {
            out_stats[2] += diffs;
          }
        }
      }

      for(int j = 0; j < NUM_GLOB_CH; ++j) {
        const double d = std::fabs((double)rowGlobPred[j] - (double)rowGlobGold1[j]);
        if(j == 14 && d > 0.5 && rowGlobGold1[14] > 0.5f && rowGlobPred[14] < 0.5f && hist.consecutiveEndingPasses < 1)
          continue;
        if(d > *out_max_glob_diff)
          *out_max_glob_diff = d;
        if(d > 1e-5)
          out_stats[3] += 1;
      }

      pla = nextPla;
    }
  }
}

} // extern "C"
