// Standalone KataGo CUDA Paired-Opening Match Runner (katago_paired_match)
// Links against official/build_cuda/CMakeFiles/katago.dir/*.o without modifying official/.
// Guarantees exact 1-to-1 Black/White color swaps on EVERY opening in -startposes
// while running numGameThreads (e.g. 32) concurrent games sharing a single GPU NN batcher.

#include "core/config_parser.h"
#include "core/fileutils.h"
#include "core/global.h"
#include "core/logger.h"
#include "core/makedir.h"
#include "core/rand.h"
#include "core/test.h"
#include "core/timer.h"
#include "dataio/sgf.h"
#include "neuralnet/nninputs.h"
#include "program/play.h"
#include "program/playsettings.h"
#include "program/setup.h"
#include "search/asyncbot.h"
#include "search/patternbonustable.h"
#include "external/nlohmann_json/json.hpp"

#include <atomic>
#include <csignal>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace std;

static std::atomic<bool> shouldStop(false);
static void signalHandler(int signal) {
  if(signal == SIGINT || signal == SIGTERM) {
    shouldStop.store(true);
  }
}

struct PairedTask {
  int taskIdx;
  int openingIdx;
  int repeatIdx;
  int bBotIdx;
  int wBotIdx;
};

static void printUsage(const char* prog) {
  cerr << "Usage: " << prog
       << " -config <match.cfg> -startposes <openings.startposes.txt>"
       << " [-sgf-output-dir <dir>] [-log-file <file>] [-results-jsonl <file>]"
       << " [-repeats <N>] [-seed <str>] [-dry-run]\n";
}

int main(int argc, char** argv) {
  string cfgFile;
  string startPosesFile;
  string sgfOutputDir;
  string logFile;
  string resultsJsonlFile;
  string seedOverride;
  int repeats = 1;
  bool dryRun = false;

  for(int i = 1; i < argc; ++i) {
    string a = argv[i];
    auto needVal = [&](const string& flag) -> string {
      if(i + 1 >= argc) {
        cerr << "Missing value for " << flag << endl;
        printUsage(argv[0]);
        exit(1);
      }
      return argv[++i];
    };
    if(a == "-config" || a == "-config-file" || a == "--config")
      cfgFile = needVal(a);
    else if(a == "-startposes" || a == "--startposes")
      startPosesFile = needVal(a);
    else if(a == "-sgf-output-dir" || a == "--sgf-output-dir")
      sgfOutputDir = needVal(a);
    else if(a == "-log-file" || a == "--log-file")
      logFile = needVal(a);
    else if(a == "-results-jsonl" || a == "--results-jsonl")
      resultsJsonlFile = needVal(a);
    else if(a == "-repeats" || a == "--repeats")
      repeats = stoi(needVal(a));
    else if(a == "-seed" || a == "--seed")
      seedOverride = needVal(a);
    else if(a == "-dry-run" || a == "--dry-run")
      dryRun = true;
    else if(a == "-h" || a == "--help") {
      printUsage(argv[0]);
      return 0;
    }
    else {
      cerr << "Unknown argument: " << a << endl;
      printUsage(argv[0]);
      return 1;
    }
  }

  if(cfgFile.empty() || startPosesFile.empty() || repeats < 1) {
    printUsage(argv[0]);
    return 1;
  }

  Board::initHash();
  ScoreValue::initTables();

  ConfigParser cfg(cfgFile);
  Logger logger(&cfg);
  if(!logFile.empty())
    logger.addFile(logFile);

  logger.write("katago_paired_match starting...");

  vector<SearchParams> paramss = Setup::loadParams(cfg, Setup::SETUP_FOR_MATCH);
  int numBots = (int)paramss.size();
  if(numBots < 2)
    throw StringError("katago_paired_match requires numBots >= 2");

  vector<string> botNames(numBots);
  vector<string> nnModelFilesByBot(numBots);
  for(int i = 0; i < numBots; ++i) {
    string idxStr = Global::intToString(i);
    botNames[i] = cfg.getString("botName" + idxStr);
    if(cfg.contains("nnModelFile" + idxStr))
      nnModelFilesByBot[i] = cfg.getString("nnModelFile" + idxStr);
    else
      nnModelFilesByBot[i] = cfg.getString("nnModelFile");
  }

  // Ensure distinct bot names
  {
    map<string, int> seen;
    for(int i = 0; i < numBots; ++i) {
      if(seen.count(botNames[i]))
        throw StringError("Duplicate botName: " + botNames[i]);
      seen[botNames[i]] = i;
    }
  }

  int numGameThreads = cfg.getInt("numGameThreads", 1, 16384);
  if(cfg.contains("numGamesTotal"))
    cfg.markKeyUsed("numGamesTotal");
  int64_t logGamesEvery = cfg.contains("logGamesEvery") ? cfg.getInt64("logGamesEvery", 1, 1000000) : 20;

  PlaySettings playSettings = PlaySettings::loadForMatch(cfg);
  GameRunner* gameRunner = seedOverride.empty()
    ? new GameRunner(cfg, playSettings, logger)
    : new GameRunner(cfg, seedOverride + ":gameInit", playSettings, logger);

  const GameInitializer* gameInit = gameRunner->getGameInitializer();
  int minBoardX = gameInit->getMinBoardXSize();
  int minBoardY = gameInit->getMinBoardYSize();
  int maxBoardX = gameInit->getMaxBoardXSize();
  int maxBoardY = gameInit->getMaxBoardYSize();

  // Load all exact startposes from -startposes file
  vector<Sgf::PositionSample> openings;
  {
    vector<string> lines = FileUtils::readFileLines(startPosesFile, '\n');
    for(const string& rawLine : lines) {
      string line = Global::trim(rawLine);
      if(line.empty())
        continue;
      Sgf::PositionSample sample = Sgf::PositionSample::ofJsonLine(line);
      Rules rulesBuf;
      int encoreBuf = 0;
      string errMsg;
      if(!gameInit->tryGetStartPosRules(sample, Rules(), rulesBuf, encoreBuf, errMsg))
        throw StringError("Invalid rules/encore in startposes: " + errMsg + "\n" + line);
      if(!sample.hasValidWeights(errMsg))
        throw StringError("Invalid weight in startposes: " + errMsg + "\n" + line);
      minBoardX = std::min(minBoardX, sample.board.x_size);
      minBoardY = std::min(minBoardY, sample.board.y_size);
      maxBoardX = std::max(maxBoardX, sample.board.x_size);
      maxBoardY = std::max(maxBoardY, sample.board.y_size);
      openings.push_back(std::move(sample));
    }
  }
  if(openings.empty())
    throw StringError("No openings loaded from " + startPosesFile);

  // Build deterministic 1-to-1 paired Black/White task list across all openings & bot pairs
  vector<PairedTask> tasks;
  int taskCounter = 0;
  for(int r = 0; r < repeats; ++r) {
    for(int op = 0; op < (int)openings.size(); ++op) {
      for(int i = 0; i < numBots; ++i) {
        for(int j = i + 1; j < numBots; ++j) {
          tasks.push_back({taskCounter++, op, r, i, j});
          tasks.push_back({taskCounter++, op, r, j, i});
        }
      }
    }
  }

  logger.write(
    "Loaded " + Global::uint64ToString(openings.size()) + " exact startposes; scheduled " +
    Global::uint64ToString(tasks.size()) + " strictly paired games (" +
    Global::intToString(numGameThreads) + " concurrent game threads)"
  );

  if(dryRun) {
    // Mark NN/CUDA keys used so unusedKeys() checks the full config strictly without opening CUDA.
    for(const char* k : {
      "nnMaxBatchSize", "nnCacheSizePowerOfTwo", "nnMutexPoolSizePowerOfTwo",
      "nnRandomize", "numNNServerThreadsPerModel", "cudaGpuToUse",
      "cudaUseFP16", "cudaUseNHWC"
    }) {
      if(cfg.contains(k))
        cfg.markKeyUsed(k);
    }
    auto unused = cfg.unusedKeys();
    for(const string& k : unused)
      cerr << "UNUSED CONFIG KEY: " << k << endl;
    cout << "DRY_RUN_OK openings=" << openings.size()
         << " tasks=" << tasks.size()
         << " bots=" << numBots
         << " gameThreads=" << numGameThreads
         << " maxVisits0=" << paramss[0].maxVisits
         << " board=" << maxBoardX << "x" << maxBoardY
         << " unusedKeys=" << unused.size() << endl;
    delete gameRunner;
    ScoreValue::freeTables();
    return unused.empty() ? 0 : 2;
  }

  int maxBotThreads = 0;
  for(int i = 0; i < numBots; ++i)
    maxBotThreads = std::max(maxBotThreads, paramss[i].numThreads);
  int expectedConcurrentEvals = maxBotThreads * numGameThreads;

  Rand seedRand = seedOverride.empty() ? Rand() : Rand(seedOverride);
  const string gameSeedBase = Global::uint64ToHexString(seedRand.nextUInt64());

  Setup::initializeSession(cfg);
  const bool defaultRequireExactNNLen = (minBoardX == maxBoardX && minBoardY == maxBoardY);
  const vector<string> expectedSha256s;
  Setup::LoadedNNEvaluators nnEvals = Setup::initializeNNEvaluators(
    nnModelFilesByBot, nnModelFilesByBot, expectedSha256s, cfg, logger, seedRand,
    expectedConcurrentEvals, maxBoardX, maxBoardY,
    Setup::MaxBatchSizeRequest::requireFromConfig(), defaultRequireExactNNLen, false,
    Setup::SETUP_FOR_MATCH
  );
  logger.write("Loaded neural nets");
  for(const NNEvaluator* nnEval : nnEvals.distinct)
    Setup::checkNNBufferFitsBoardSize(nnEval, maxBoardX, maxBoardY);
  vector<NNEvaluator*> nnEvalsByBot = nnEvals.byIdx;

  vector<unique_ptr<PatternBonusTable>> patternBonusTables = Setup::loadAvoidSgfPatternBonusTables(cfg, logger);
  testAssert((int)patternBonusTables.size() == numBots);

  cfg.warnUnusedKeys(cerr, &logger);
  for(int i = 0; i < numBots; ++i)
    Setup::maybeWarnHumanSLParams(paramss[i], nnEvalsByBot[i], NULL, cerr, &logger);

  if(!sgfOutputDir.empty())
    MakeDir::make(sgfOutputDir);

  ofstream* resultsOut = nullptr;
  if(!resultsJsonlFile.empty()) {
    resultsOut = new ofstream();
    FileUtils::open(*resultsOut, resultsJsonlFile);
  }

  std::signal(SIGINT, signalHandler);
  std::signal(SIGTERM, signalHandler);

  std::atomic<size_t> nextTaskIdx(0);
  std::mutex statsMutex;
  int64_t completedGames = 0;
  map<string, double> timeUsedByBotMap;
  map<string, double> movesByBotMap;

  ClockTimer totalTimer;

  auto workerLoop = [&](int threadId, uint64_t threadHash) {
    ofstream* sgfOut = nullptr;
    if(!sgfOutputDir.empty()) {
      sgfOut = new ofstream();
      FileUtils::open(*sgfOut, sgfOutputDir + "/t" + Global::intToString(threadId) + "_" + Global::uint64ToHexString(threadHash) + ".sgfs");
    }
    auto shouldStopFunc = []() noexcept { return shouldStop.load(); };
    WaitableFlag* shouldPause = nullptr;

    while(!shouldStop.load()) {
      size_t idx = nextTaskIdx.fetch_add(1);
      if(idx >= tasks.size())
        break;

      const PairedTask& task = tasks[idx];
      MatchPairer::BotSpec botSpecB{task.bBotIdx, botNames[task.bBotIdx], nnEvalsByBot[task.bBotIdx], paramss[task.bBotIdx]};
      MatchPairer::BotSpec botSpecW{task.wBotIdx, botNames[task.wBotIdx], nnEvalsByBot[task.wBotIdx], paramss[task.wBotIdx]};

      string seed = gameSeedBase + ":task" + Global::intToString(task.taskIdx);
      std::function<void(const MatchPairer::BotSpec&, Search*)> afterInit =
        [&patternBonusTables](const MatchPairer::BotSpec& spec, Search* search) {
          assert(spec.botIdx < (int)patternBonusTables.size());
          search->setCopyOfExternalPatternBonusTable(patternBonusTables[spec.botIdx]);
        };

      FinishedGameData* gameData = gameRunner->runGame(
        seed, botSpecB, botSpecW, NULL, &openings[task.openingIdx], logger,
        shouldStopFunc, shouldPause, nullptr, afterInit, nullptr
      );

      if(gameData != nullptr) {
        if(sgfOut != nullptr) {
          ostringstream sgfBuf;
          WriteSgf::writeSgf(sgfBuf, gameData->bName, gameData->wName, gameData->endHist, gameData, false, true);
          string sgfStr = sgfBuf.str();
          // Tag ground-truth opening_id and task_idx cleanly in root SGF header (zero transposition ambiguity)
          if(sgfStr.rfind("(;", 0) == 0) {
            char gnBuf[64];
            snprintf(gnBuf, sizeof(gnBuf), "GN[op%03d_t%04d]", task.openingIdx, task.taskIdx);
            sgfStr.insert(2, gnBuf);
          }
          (*sgfOut) << sgfStr << "\n";
          sgfOut->flush();
        }

        // Extract clean per-game record for results.jsonl
        string resStr = WriteSgf::gameResultNoSgfTag(gameData->endHist);
        string winnerStr = "D";
        if(gameData->endHist.isGameFinished && !gameData->endHist.isNoResult) {
          if(gameData->endHist.winner == P_BLACK) winnerStr = "B";
          else if(gameData->endHist.winner == P_WHITE) winnerStr = "W";
        }
        int numMoves = (int)gameData->endHist.moveHistory.size();
        bool resigned = gameData->endHist.isResignation;

        {
          lock_guard<mutex> lock(statsMutex);
          completedGames += 1;
          timeUsedByBotMap[gameData->bName] += gameData->bTimeUsed;
          timeUsedByBotMap[gameData->wName] += gameData->wTimeUsed;
          movesByBotMap[gameData->bName] += (double)gameData->bMoveCount;
          movesByBotMap[gameData->wName] += (double)gameData->wMoveCount;

          if(resultsOut != nullptr) {
            nlohmann::json row;
            row["task_idx"] = task.taskIdx;
            row["opening_id"] = task.openingIdx;
            row["opening_meta"] = openings[task.openingIdx].metadata;
            row["repeat_idx"] = task.repeatIdx;
            row["pb"] = gameData->bName;
            row["pw"] = gameData->wName;
            row["winner"] = winnerStr;
            row["re"] = resStr;
            row["resigned"] = resigned;
            row["num_moves"] = numMoves;
            (*resultsOut) << row.dump() << "\n";
            resultsOut->flush();
          }

          if(completedGames % logGamesEvery == 0 || completedGames == (int64_t)tasks.size()) {
            double secs = totalTimer.getSeconds();
            logger.write(
              "Completed " + Global::int64ToString(completedGames) + "/" +
              Global::uint64ToString(tasks.size()) + " paired games in " +
              Global::doubleToString(secs) + "s (" +
              Global::doubleToString(secs > 0 ? 60.0 * completedGames / secs : 0.0) + " games/min)"
            );
          }
        }
        delete gameData;
      }
    }

    if(sgfOut != nullptr) {
      sgfOut->close();
      delete sgfOut;
    }
  };

  Rand hashRand = seedOverride.empty() ? Rand() : Rand(seedOverride + ":hash");
  int actualThreads = std::min(numGameThreads, (int)tasks.size());
  vector<thread> threads;
  threads.reserve(actualThreads);
  for(int t = 0; t < actualThreads; ++t) {
    uint64_t h = hashRand.nextUInt64();
    threads.emplace_back([&logger, &workerLoop, t, h]() {
      Logger::logThreadUncaught("paired match loop", &logger, [&]() { workerLoop(t, h); });
    });
  }
  for(auto& th : threads)
    th.join();

  if(resultsOut != nullptr) {
    resultsOut->close();
    delete resultsOut;
  }

  for(auto& pair : timeUsedByBotMap) {
    logger.write(
      "Avg move time used by " + pair.first + " " +
      Global::doubleToString(pair.second / std::max(1.0, movesByBotMap[pair.first])) + "s over " +
      Global::doubleToString(movesByBotMap[pair.first]) + " moves"
    );
  }

  delete gameRunner;
  nnEvalsByBot.clear();
  for(NNEvaluator* ev : nnEvals.distinct) {
    if(ev != nullptr) {
      logger.write(ev->getModelFileName());
      logger.write("NN rows: " + Global::int64ToString(ev->numRowsProcessed()));
      logger.write("NN batches: " + Global::int64ToString(ev->numBatchesProcessed()));
      logger.write("NN avg batch size: " + Global::doubleToString(ev->averageProcessedBatchSize()));
      delete ev;
    }
  }
  NeuralNet::globalCleanup();
  ScoreValue::freeTables();
  return shouldStop.load() ? 130 : 0;
}
