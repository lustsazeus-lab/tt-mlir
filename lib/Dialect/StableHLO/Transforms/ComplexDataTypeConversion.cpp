// SPDX-FileCopyrightText: (c) 2024 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "ttmlir/Dialect/StableHLO/Transforms/Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Func/Transforms/FuncConversions.h"
#include "mlir/IR/BuiltinDialect.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "stablehlo/dialect/StablehloOps.h"

using namespace mlir;

namespace mlir::tt::stablehlo {
#define GEN_PASS_DEF_STABLEHLOCOMPLEXDATATYPECONVERSIONPASS
#include "ttmlir/Dialect/StableHLO/Transforms/Passes.h.inc"

namespace {

// ---------------------------------------------------------------------------
// Transpose helpers
// ---------------------------------------------------------------------------

// Move the trailing dim to the front: [..., 2] → [2, ...]
// perm = [rank-1, 0, 1, ..., rank-2]
static Value transposeTrailingToLeading(Location loc, Value input,
                                        OpBuilder &builder) {
  auto type = mlir::cast<RankedTensorType>(input.getType());
  int64_t rank = type.getRank();

  SmallVector<int64_t> perm;
  perm.push_back(rank - 1);
  for (int64_t i = 0; i < rank - 1; ++i) {
    perm.push_back(i);
  }

  SmallVector<int64_t> newShape;
  newShape.push_back(type.getShape()[rank - 1]);
  for (int64_t i = 0; i < rank - 1; ++i) {
    newShape.push_back(type.getShape()[i]);
  }

  auto newType = RankedTensorType::get(newShape, type.getElementType());
  return builder
      .create<mlir::stablehlo::TransposeOp>(loc, newType, input,
                                            builder.getDenseI64ArrayAttr(perm))
      .getResult();
}

// Move the leading dim to the trailing: [2, ...] → [..., 2]
// perm = [1, 2, ..., rank-1, 0]
static Value transposeLeadingToTrailing(Location loc, Value input,
                                        OpBuilder &builder) {
  auto type = mlir::cast<RankedTensorType>(input.getType());
  int64_t rank = type.getRank();

  SmallVector<int64_t> perm;
  for (int64_t i = 1; i < rank; ++i) {
    perm.push_back(i);
  }
  perm.push_back(0);

  SmallVector<int64_t> newShape;
  for (int64_t i = 1; i < rank; ++i) {
    newShape.push_back(type.getShape()[i]);
  }
  newShape.push_back(type.getShape()[0]);

  auto newType = RankedTensorType::get(newShape, type.getElementType());
  return builder
      .create<mlir::stablehlo::TransposeOp>(loc, newType, input,
                                            builder.getDenseI64ArrayAttr(perm))
      .getResult();
}

// ---------------------------------------------------------------------------
// Conversion patterns
// ---------------------------------------------------------------------------

// stablehlo.complex(real, imag):
//   1. Unsqueeze real and imag by prepending a size-1 dim → [1, ...]
//   2. Concatenate along dim 0                          → [2, ...]
//   3. Transpose dim 0 to trailing                      → [..., 2]
struct StablehloComplexToDecomposedPattern
    : public OpConversionPattern<mlir::stablehlo::ComplexOp> {
  using OpConversionPattern<mlir::stablehlo::ComplexOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(mlir::stablehlo::ComplexOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();
    auto lhsType = mlir::cast<RankedTensorType>(adaptor.getLhs().getType());

    // Step 1: unsqueeze by prepending dim of size 1 → [1, d0, d1, ...]
    SmallVector<int64_t> unsqueezedShape;
    unsqueezedShape.push_back(1);
    for (auto d : lhsType.getShape()) {
      unsqueezedShape.push_back(d);
    }
    auto unsqueezedType =
        RankedTensorType::get(unsqueezedShape, lhsType.getElementType());
    auto reshapedLhs = rewriter.create<mlir::stablehlo::ReshapeOp>(
        loc, unsqueezedType, adaptor.getLhs());
    auto reshapedRhs = rewriter.create<mlir::stablehlo::ReshapeOp>(
        loc, unsqueezedType, adaptor.getRhs());

    // Step 2: concatenate along dim 0 → [2, d0, d1, ...]
    SmallVector<int64_t> concatShape;
    concatShape.push_back(2);
    for (auto d : lhsType.getShape()) {
      concatShape.push_back(d);
    }
    auto concatType =
        RankedTensorType::get(concatShape, lhsType.getElementType());
    auto concatOp = rewriter.create<mlir::stablehlo::ConcatenateOp>(
        loc, concatType,
        ValueRange{reshapedLhs.getResult(), reshapedRhs.getResult()},
        /*dimension=*/0);

    // Step 3: transpose dim 0 to trailing → [d0, d1, ..., 2]
    auto transposed =
        transposeLeadingToTrailing(loc, concatOp.getResult(), rewriter);
    rewriter.replaceOp(op, transposed);
    return success();
  }
};

// stablehlo.real/imag(operand: tensor<...x2xfN>):
//   1. Transpose trailing dim to front for tilize/ untilize performance → [2,
//   ...]
//   2. Slice dim 0 at [Offset, Offset+1) → [1, ...]
//   3. Reshape to squeeze the size-1    → [...]
template <typename OpTy>
struct StablehloRealImagToDecomposedPattern : public OpConversionPattern<OpTy> {
  using OpConversionPattern<OpTy>::OpConversionPattern;

  static constexpr int Offset =
      std::is_same_v<OpTy, mlir::stablehlo::RealOp> ? 0 : 1;

  LogicalResult
  matchAndRewrite(OpTy op,
                  typename OpConversionPattern<OpTy>::OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Location loc = op.getLoc();

    // Step 1: transpose [..., 2] → [2, ...]
    auto transposed =
        transposeTrailingToLeading(loc, adaptor.getOperand(), rewriter);
    auto transposedType = mlir::cast<RankedTensorType>(transposed.getType());
    int64_t rank = transposedType.getRank();
    auto transposedShape = transposedType.getShape();

    // Step 2: slice dim 0 at [Offset, Offset+1)
    SmallVector<int64_t> begins(rank, 0),
        ends(transposedShape.begin(), transposedShape.end()), steps(rank, 1);
    begins[0] = Offset;
    ends[0] = Offset + 1;
    SmallVector<int64_t> sliceShape(transposedShape.begin(),
                                    transposedShape.end());
    sliceShape[0] = 1;
    auto sliceOp = rewriter.create<mlir::stablehlo::SliceOp>(
        loc, RankedTensorType::get(sliceShape, transposedType.getElementType()),
        transposed, rewriter.getDenseI64ArrayAttr(begins),
        rewriter.getDenseI64ArrayAttr(ends),
        rewriter.getDenseI64ArrayAttr(steps));

    // Step 3: squeeze size-1 leading dim away → [...]
    auto resultType = mlir::cast<RankedTensorType>(
        this->getTypeConverter()->convertType(op.getResult().getType()));
    rewriter.replaceOpWithNewOp<mlir::stablehlo::ReshapeOp>(
        op, resultType, sliceOp.getResult());
    return success();
  }
};

template <typename OpTy>
struct ComplexTypeConversionPattern : public OpConversionPattern<OpTy> {
  using OpConversionPattern<OpTy>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(OpTy op,
                  typename OpConversionPattern<OpTy>::OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto newResultType = mlir::cast<RankedTensorType>(
        this->getTypeConverter()->convertType(op.getResult().getType()));

    if constexpr (std::is_same_v<OpTy, mlir::stablehlo::ConstantOp>) {
      auto denseAttr = mlir::cast<DenseElementsAttr>(op.getValue());
      SmallVector<APFloat> floatValues;
      for (auto complexVal :
           denseAttr.template getValues<std::complex<APFloat>>()) {
        floatValues.push_back(complexVal.real());
        floatValues.push_back(complexVal.imag());
      }
      rewriter.replaceOpWithNewOp<OpTy>(
          op, newResultType,
          DenseElementsAttr::get(newResultType, floatValues));
    } else if constexpr (std::is_same_v<OpTy,
                                        mlir::stablehlo::BroadcastInDimOp>) {
      auto dims = op.getBroadcastDimensions();
      SmallVector<int64_t> newDims(dims.begin(), dims.end());
      newDims.push_back(newResultType.getRank() - 1);
      rewriter.replaceOpWithNewOp<OpTy>(op, newResultType, adaptor.getOperand(),
                                        rewriter.getDenseI64ArrayAttr(newDims));
    } else if constexpr (std::is_same_v<OpTy, mlir::stablehlo::ReshapeOp>) {
      // ReshapeOp: pure type swap
      rewriter.replaceOpWithNewOp<OpTy>(op, newResultType,
                                        adaptor.getOperand());
    } else {
      op.emitError("Unsupported operation: " + op.getName().getStringRef());
      return failure();
    }
    return success();
  }
};

struct StableHLOComplexDataTypeConversionPass
    : public impl::StableHLOComplexDataTypeConversionPassBase<
          StableHLOComplexDataTypeConversionPass> {
  using impl::StableHLOComplexDataTypeConversionPassBase<
      StableHLOComplexDataTypeConversionPass>::
      StableHLOComplexDataTypeConversionPassBase;

  void runOnOperation() override {
    mlir::ConversionTarget target(getContext());
    target.addLegalDialect<mlir::stablehlo::StablehloDialect>();

    auto isNotComplexType = [](mlir::Operation *op) {
      auto resultType =
          mlir::cast<RankedTensorType>(op->getResult(0).getType());
      return !mlir::isa<mlir::ComplexType>(resultType.getElementType());
    };

    target.addDynamicallyLegalOp<mlir::stablehlo::ConstantOp,
                                 mlir::stablehlo::ReshapeOp,
                                 mlir::stablehlo::BroadcastInDimOp>(
        isNotComplexType);

    target.addIllegalOp<mlir::stablehlo::ComplexOp, mlir::stablehlo::RealOp,
                        mlir::stablehlo::ImagOp>();

    TypeConverter typeConverter;
    // All types map 1:1.
    typeConverter.addConversion([](Type type) { return type; });
    // tensor<...xcomplex<fN>> → tensor<...x2xfN>: append trailing dim of 2.
    typeConverter.addConversion(
        [](RankedTensorType type) -> std::optional<Type> {
          auto complexTy =
              mlir::dyn_cast<mlir::ComplexType>(type.getElementType());
          if (!complexTy) {
            return std::nullopt;
          }
          auto floatTy =
              mlir::dyn_cast<mlir::FloatType>(complexTy.getElementType());
          if (!floatTy) {
            return std::nullopt;
          }
          SmallVector<int64_t> newShape(type.getShape());
          newShape.push_back(2);
          return RankedTensorType::get(newShape, floatTy);
        });

    RewritePatternSet patterns(&getContext());
    patterns
        .add<ComplexTypeConversionPattern<mlir::stablehlo::ConstantOp>,
             ComplexTypeConversionPattern<mlir::stablehlo::ReshapeOp>,
             ComplexTypeConversionPattern<mlir::stablehlo::BroadcastInDimOp>,
             StablehloComplexToDecomposedPattern,
             StablehloRealImagToDecomposedPattern<mlir::stablehlo::RealOp>,
             StablehloRealImagToDecomposedPattern<mlir::stablehlo::ImagOp>>(
            typeConverter, &getContext());

    populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(
        patterns, typeConverter);
    target.addDynamicallyLegalOp<func::FuncOp>([&](func::FuncOp op) {
      return typeConverter.isSignatureLegal(op.getFunctionType()) &&
             typeConverter.isLegal(&op.getBody());
    });
    populateReturnOpTypeConversionPattern(patterns, typeConverter);
    target.addDynamicallyLegalOp<func::ReturnOp>(
        [&](func::ReturnOp op) { return typeConverter.isLegal(op); });

    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns)))) {
      signalPassFailure();
    }
  }
};
} // namespace
} // namespace mlir::tt::stablehlo
