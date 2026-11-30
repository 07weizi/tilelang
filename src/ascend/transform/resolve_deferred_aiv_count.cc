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
  explicit DeferredAivCountResolver(bool is_960) : is_960_(is_960) {}

  Stmt Rewrite(const Stmt &stmt) { return VisitStmt(stmt); }

private:
  Stmt VisitStmt_(const SBlockNode *op) final {
    if (op->name_hint == "tilelang_root") {
      ICHECK(op->annotations.count(kDeferredAivCount))
          << "All tilelang_root blocks in one PrimFunc must share the same "
             "frontend Ascend Target context";
      ++roots_;
      SBlock block;
      if (is_960_) {
        bool previous = in_root_;
        in_root_ = true;
        block = Downcast<SBlock>(StmtMutator::VisitStmt_(op));
        in_root_ = previous;
      } else {
        block = ffi::GetRef<SBlock>(op);
      }
      auto annotations = block->annotations;
      annotations.erase(kDeferredAivCount);
      if (is_960_)
        annotations.Set("vector_count", Integer(1));
      block.CopyOnWrite()->annotations = std::move(annotations);
      return block;
    }
    SBlock block = Downcast<SBlock>(StmtMutator::VisitStmt_(op));
    if (is_960_ && in_root_ && op->name_hint == "VECTOR") {
      auto annotations = block->annotations;
      annotations.Set("vector_count", Integer(1));
      block.CopyOnWrite()->annotations = std::move(annotations);
    }
    return block;
  }

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    int before = roots_;
    Stmt result = StmtMutator::VisitStmt_(op);
    if (!is_960_ || (!in_root_ && roots_ == before) ||
        op->attr_key != tirx::attr::thread_extent)
      return result;
    const auto *iv = op->node.as<IterVarNode>();
    if (!iv || iv->thread_tag != "cthread")
      return result;
    PrimExpr extent = Integer(1);
    IterVar thread(Range::FromMinExtent(iv->dom->min, extent), iv->var,
                   iv->iter_type, iv->thread_tag);
    AttrStmt attr = Downcast<AttrStmt>(result);
    auto *writer = attr.CopyOnWrite();
    writer->node = thread;
    writer->value = extent;
    return attr;
  }

  bool is_960_;
  bool in_root_{false};
  int roots_{0};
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
    func.CopyOnWrite()->body =
        DeferredAivCountResolver(TargetIsAscend960(target.value()))
            .Rewrite(func->body);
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
