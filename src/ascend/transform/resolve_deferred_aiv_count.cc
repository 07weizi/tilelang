/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*!
 * \file resolve_deferred_aiv_count.cc
 * \brief Resolve frontend AIV counts when the Target was bound after tracing.
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/tirx/function.h>
#include <tvm/tirx/stmt.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include "ascend/target_utils.h"

namespace tvm {
namespace tl {

using namespace tirx;

namespace {

constexpr const char *kDeferredAivCount = "tl.aiv_count_deferred";

// All launches in one PrimFunc use the same frontend Target context. Inspect
// only the outer wrappers and the first root on the common no-op path.
class FirstKernelRoot : public StmtVisitor {
public:
  void Inspect(const Stmt &stmt) { VisitStmt(stmt); }
  bool Found() const { return found_; }
  bool Deferred() const { return deferred_; }

private:
  void VisitStmt(const Stmt &stmt) final {
    if (!found_)
      StmtVisitor::VisitStmt(stmt);
  }

  void VisitStmt_(const SBlockNode *op) final {
    if (op->name_hint == "tilelang_root") {
      found_ = true;
      deferred_ = op->annotations.count(kDeferredAivCount);
      return;
    }
    StmtVisitor::VisitStmt_(op);
  }

  bool found_{false};
  bool deferred_{false};
};

class DeferredAivCountResolver : public StmtMutator {
public:
  explicit DeferredAivCountResolver(bool target_960) : target_960_(target_960) {}
  Stmt Rewrite(const Stmt &stmt) { return VisitStmt(stmt); }

private:
  int Resolve(int requested) const {
    return target_960_ ? 1 : (requested == -1 ? 2 : requested);
  }

  Stmt VisitStmt_(const SBlockNode *op) final {
    if (op->name_hint != "tilelang_root" && op->name_hint != "VECTOR")
      return StmtMutator::VisitStmt_(op);

    const bool root = op->name_hint == "tilelang_root";
    const bool mixed = op->annotations.count("tl.aiv_requested");
    int requested = -1;
    if (mixed) {
      const auto *imm = op->annotations.Get("tl.aiv_requested").value().as<IntImmNode>();
      ICHECK(imm);
      requested = imm->value;
    } else if (!root) {
      // Existing explicit regions are retained when no provisional request
      // was recorded for this region.
      return StmtMutator::VisitStmt_(op);
    }
    int desired = Resolve(requested);
    int previous = active_count_;
    active_count_ = desired;
    if (root)
      last_root_count_ = desired;
    SBlock block = Downcast<SBlock>(StmtMutator::VisitStmt_(op));
    active_count_ = previous;

    auto annotations = block->annotations;
    int current = 2;
    if (auto value = annotations.Get("vector_count")) {
      const auto *imm = value.value().as<IntImmNode>();
      ICHECK(imm);
      current = imm->value;
    }
    if (root && current != desired && annotations.count("tl.aiv_extent_read")) {
      auto source = annotations.Get(kDeferredAivCount);
      ICHECK(source);
      ICHECK(false) << "T.get_block_extent(1) returned " << current
                 << " during tracing for Ascend " << source.value()
                 << ", but the build Target requires " << desired
                 << "; construct the PrimFunc inside the final Ascend Target context";
    }
    if (current == desired)
      return block;
    if (root && !mixed && !target_960_)
      annotations.erase("vector_count");
    else
      annotations.Set("vector_count", Integer(desired));
    block.CopyOnWrite()->annotations = std::move(annotations);
    return block;
  }

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    Stmt result = StmtMutator::VisitStmt_(op);
    if (op->attr_key != tirx::attr::thread_extent)
      return result;
    const auto *iv = op->node.as<IterVarNode>();
    if (!iv || iv->thread_tag != "cthread")
      return result;
    int desired = active_count_ == -1 ? last_root_count_ : active_count_;
    if (desired == -1)
      return result;
    const auto *imm = op->value.as<IntImmNode>();
    if (imm && imm->value == desired)
      return result;
    PrimExpr extent = Integer(desired);
    IterVar thread(Range::FromMinExtent(iv->dom->min, extent), iv->var,
                   iv->iter_type, iv->thread_tag);
    AttrStmt attr = Downcast<AttrStmt>(result);
    auto *writer = attr.CopyOnWrite();
    writer->node = thread;
    writer->value = extent;
    return attr;
  }

  bool target_960_;
  int active_count_{-1};
  int last_root_count_{-1};
};

} // namespace

tvm::transform::Pass ResolveDeferredAivCount() {
  auto pass_func = [](PrimFunc func, const IRModule &,
                      const tvm::transform::PassContext &) {
    FirstKernelRoot first;
    first.Inspect(func->body);
    if (!first.Found() || !first.Deferred())
      return func;

    auto target = func->GetAttr<Target>(tvm::attr::kTarget);
    ICHECK(target.has_value())
        << "ResolveDeferredAivCount requires BindTarget to run first";
    Stmt body = DeferredAivCountResolver(TargetIsAscend960(target.value()))
                    .Rewrite(func->body);
    if (!body.same_as(func->body))
      func.CopyOnWrite()->body = std::move(body);
    return func;
  };
  return tirx::transform::CreatePrimFuncPass(pass_func, 0,
                                             "tl.ResolveDeferredAivCount", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.ResolveDeferredAivCount",
                        ResolveDeferredAivCount);
}

} // namespace tl
} // namespace tvm
