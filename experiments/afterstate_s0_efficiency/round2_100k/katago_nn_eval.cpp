// Standalone Bit-Exact KataGo C++ CUDA Neural Net Evaluator (katago_nn_eval)
// Links against official/build_cuda/CMakeFiles/katago.dir/*.o (minus main.cpp.o).
// Supports ALL official KataGo model versions (v8 .txt.gz AND v17 .bin.gz)!
//
// Usage:
//   ./katago_nn_eval --check-load <model_path>
//   ./katago_nn_eval --serve <model_path> [max_batch=512] [use_fp16=1]
//     stdin protocol (line-based):
//       EVAL <N> <need_own:0|1> <x_f32_path> <g_f32_path> <pol_out> <val_out> <sc_out> <own_out>
//       QUIT

#include "core/config_parser.h"
#include "core/global.h"
#include "core/logger.h"
#include "neuralnet/desc.h"
#include "neuralnet/modelversion.h"
#include "neuralnet/nneval.h"
#include "neuralnet/nninputs.h"
#include "neuralnet/nninterface.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace std;

static void readBinaryFile(const string& path, float* dst, size_t count) {
  ifstream f(path, ios::binary);
  if(!f) {
    cerr << "ERROR: cannot open input file: " << path << endl;
    exit(2);
  }
  f.read(reinterpret_cast<char*>(dst), static_cast<streamsize>(count * sizeof(float)));
  if(!f || static_cast<size_t>(f.gcount()) != count * sizeof(float)) {
    cerr << "ERROR: short read on " << path << " expected " << count * sizeof(float) << " got " << f.gcount() << endl;
    exit(3);
  }
}

static void writeBinaryFile(const string& path, const float* src, size_t count) {
  ofstream f(path, ios::binary | ios::trunc);
  if(!f) {
    cerr << "ERROR: cannot open output file: " << path << endl;
    exit(4);
  }
  f.write(reinterpret_cast<const char*>(src), static_cast<streamsize>(count * sizeof(float)));
  if(!f) {
    cerr << "ERROR: write failed on " << path << endl;
    exit(5);
  }
}

int main(int argc, char** argv) {
  if(argc < 3) {
    cerr << "Usage:\n"
         << "  " << argv[0] << " --check-load <model_path>\n"
         << "  " << argv[0] << " --serve <model_path> [max_batch=512] [use_fp16=1]\n";
    return 1;
  }

  string mode = argv[1];
  string modelPath = argv[2];
  int maxBatch = (argc >= 4) ? atoi(argv[3]) : 512;
  bool useFP16 = (argc >= 5) ? (atoi(argv[4]) != 0) : true;
  if(mode == "--check-load") {
    maxBatch = 4;
  }

  const int nnXLen = 19;
  const int nnYLen = 19;
  const int policySize = nnXLen * nnYLen + 1;  // 362
  const int spatialArea = nnXLen * nnYLen;     // 361

  NeuralNet::globalInitialize();

  Logger logger(nullptr, false, false, false, false);
  ConfigParser cfg;

  LoadedModel* loadedModel = NeuralNet::loadModelFile(modelPath, "");
  const ModelDesc& desc = NeuralNet::getModelDesc(loadedModel);
  const int modelVersion = desc.modelVersion;
  const int nSpatial = NNModelVersion::getNumSpatialFeatures(modelVersion);
  const int nGlobal = NNModelVersion::getNumGlobalFeatures(modelVersion);
  const int64_t nParams = desc.getNumParameters();

  vector<int> gpuIdxs = {0};
  ComputeContext* ctx = NeuralNet::createComputeContext(
    gpuIdxs, &logger, nnXLen, nnYLen, "",
    useFP16 ? enabled_t::True : enabled_t::False,
    loadedModel, cfg
  );
  // Re-read postProcessParams AFTER createComputeContext per nninterface.h contract!
  const ModelPostProcessParams pp = NeuralNet::getModelDesc(loadedModel).postProcessParams;
  const float outScale = pp.outputScaleMultiplier;
  const double scMul = pp.scoreMeanMultiplier;

  ComputeHandle* handle = NeuralNet::createComputeHandle(
    ctx, loadedModel, &logger, maxBatch,
    /*requireExactNNLen=*/true,
    /*inputsUseNHWC=*/true,
    /*gpuIdxForThisThread=*/0,
    /*serverThreadIdx=*/0
  );
  InputBuffers* inputBuffers = NeuralNet::createInputBuffers(loadedModel, maxBatch, nnXLen, nnYLen);

  // Preallocate reusable per-batch input/output buffers
  vector<unique_ptr<NNResultBuf>> ownedInputs(maxBatch);
  vector<NNResultBuf*> inputPtrs(maxBatch);
  vector<unique_ptr<NNOutput>> ownedOutputs(maxBatch);
  vector<NNOutput*> outputPtrs(maxBatch);
  vector<float> ownScratch(static_cast<size_t>(maxBatch) * spatialArea, 0.0f);

  for(int i = 0; i < maxBatch; ++i) {
    ownedInputs[i] = make_unique<NNResultBuf>();
    ownedInputs[i]->rowSpatialBuf.assign(static_cast<size_t>(nSpatial) * spatialArea, 0.0f);
    ownedInputs[i]->rowGlobalBuf.assign(static_cast<size_t>(nGlobal), 0.0f);
    ownedInputs[i]->hasRowMeta = false;
    ownedInputs[i]->symmetry = 0;
    ownedInputs[i]->policyOptimism = 0.0f;
    inputPtrs[i] = ownedInputs[i].get();

    ownedOutputs[i] = make_unique<NNOutput>();
    ownedOutputs[i]->nnXLen = nnXLen;
    ownedOutputs[i]->nnYLen = nnYLen;
    ownedOutputs[i]->whiteOwnerMap = nullptr;
    ownedOutputs[i]->noisedPolicyProbs = nullptr;
    outputPtrs[i] = ownedOutputs[i].get();
  }

  if(mode == "--check-load") {
    // Run a 4-board forward smoke test with plane 0 = all 1s (NHWC: [pos, c])
    for(int i = 0; i < maxBatch; ++i) {
      for(int pos = 0; pos < spatialArea; ++pos) {
        ownedInputs[i]->rowSpatialBuf[static_cast<size_t>(pos) * nSpatial + 0] = 1.0f;
      }
      ownedOutputs[i]->whiteOwnerMap = ownScratch.data() + static_cast<size_t>(i) * spatialArea;
    }
    NeuralNet::getOutput(handle, inputBuffers, maxBatch, inputPtrs.data(), outputPtrs);
    float p0 = ownedOutputs[0]->policyProbs[0] * outScale;
    float w0 = ownedOutputs[0]->whiteWinProb * outScale;
    if(!isfinite(p0) || !isfinite(w0)) {
      cerr << "ERROR: non-finite output in smoke test!" << endl;
      return 6;
    }
    cout << "OK version=" << modelVersion
         << " params=" << nParams
         << " nSpatial=" << nSpatial
         << " nGlobal=" << nGlobal
         << " outScale=" << outScale
         << " scMul=" << scMul
         << " smoke_p0=" << p0
         << " smoke_w0=" << w0 << endl;
  }
  else if(mode == "--serve") {
    if(nSpatial != 22 || nGlobal != 19) {
      cerr << "ERROR: expected V7 features (22, 19), got (" << nSpatial << ", " << nGlobal << ")" << endl;
      return 7;
    }
    cout << "READY version=" << modelVersion
         << " params=" << nParams
         << " outScale=" << outScale
         << " scMul=" << scMul << endl;
    cout.flush();

    string line;
    vector<float> xAll, gAll, polAll, valAll, scAll, ownAll;
    while(getline(cin, line)) {
      if(line.empty()) continue;
      istringstream iss(line);
      string cmd;
      iss >> cmd;
      if(cmd == "QUIT") break;
      if(cmd != "EVAL") {
        cerr << "ERROR: unknown command: " << cmd << endl;
        return 8;
      }
      size_t N = 0;
      int needOwn = 0;
      string xPath, gPath, polPath, valPath, scPath, ownPath;
      iss >> N >> needOwn >> xPath >> gPath >> polPath >> valPath >> scPath >> ownPath;

      xAll.resize(N * 22 * spatialArea);
      gAll.resize(N * 19);
      readBinaryFile(xPath, xAll.data(), xAll.size());
      readBinaryFile(gPath, gAll.data(), gAll.size());

      polAll.resize(N * policySize);
      valAll.resize(N * 3);
      scAll.resize(N);
      if(needOwn) ownAll.resize(N * spatialArea);

      for(size_t start = 0; start < N; start += static_cast<size_t>(maxBatch)) {
        int bs = static_cast<int>(min<size_t>(static_cast<size_t>(maxBatch), N - start));
        vector<NNOutput*> batchOuts(bs);
        for(int i = 0; i < bs; ++i) {
          size_t idx = start + static_cast<size_t>(i);
          const float* srcNCHW = xAll.data() + idx * 22 * spatialArea;
          float* dstNHWC = ownedInputs[i]->rowSpatialBuf.data();
          for(int pos = 0; pos < spatialArea; ++pos) {
            float* dstRow = dstNHWC + pos * 22;
            for(int c = 0; c < 22; ++c) {
              dstRow[c] = srcNCHW[c * spatialArea + pos];
            }
          }
          memcpy(ownedInputs[i]->rowGlobalBuf.data(), gAll.data() + idx * 19, 19 * sizeof(float));
          ownedOutputs[i]->whiteOwnerMap = needOwn ? (ownScratch.data() + static_cast<size_t>(i) * spatialArea) : nullptr;
          batchOuts[i] = ownedOutputs[i].get();
        }
        NeuralNet::getOutput(handle, inputBuffers, bs, inputPtrs.data(), batchOuts);

        for(int i = 0; i < bs; ++i) {
          size_t idx = start + static_cast<size_t>(i);
          const NNOutput* o = batchOuts[i];
          float* polDst = polAll.data() + idx * policySize;
          for(int m = 0; m < policySize; ++m) {
            polDst[m] = o->policyProbs[m] * outScale;
          }
          float* valDst = valAll.data() + idx * 3;
          valDst[0] = o->whiteWinProb * outScale;
          valDst[1] = o->whiteLossProb * outScale;
          valDst[2] = o->whiteNoResultProb * outScale;
          // Exact KataGo scoremean postprocessing (post[8] in PyTorch == scoreMeanPreScaled * scoreMeanMultiplier)
          scAll[idx] = static_cast<float>(static_cast<double>(o->whiteScoreMean) * static_cast<double>(outScale) * scMul);
          if(needOwn) {
            const float* oSrc = ownScratch.data() + static_cast<size_t>(i) * spatialArea;
            float* oDst = ownAll.data() + idx * spatialArea;
            for(int p = 0; p < spatialArea; ++p) {
              oDst[p] = tanhf(oSrc[p] * outScale);
            }
          }
        }
      }

      writeBinaryFile(polPath, polAll.data(), polAll.size());
      writeBinaryFile(valPath, valAll.data(), valAll.size());
      writeBinaryFile(scPath, scAll.data(), scAll.size());
      if(needOwn) writeBinaryFile(ownPath, ownAll.data(), ownAll.size());

      cout << "OK " << N << endl;
      cout.flush();
    }
  }
  else {
    cerr << "ERROR: unknown mode: " << mode << endl;
    return 9;
  }

  // Clear borrowed whiteOwnerMap pointers before ~NNOutput() runs delete[] whiteOwnerMap!
  for(int i = 0; i < maxBatch; ++i) {
    ownedOutputs[i]->whiteOwnerMap = nullptr;
  }
  NeuralNet::freeInputBuffers(inputBuffers);
  NeuralNet::freeComputeHandle(handle);
  NeuralNet::freeComputeContext(ctx);
  NeuralNet::freeLoadedModel(loadedModel);
  NeuralNet::globalCleanup();
  return 0;
}
