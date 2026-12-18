def stripe(op):
    def arrange(t):
        return t.view(op.n//256,16,t.shape[1],-1).transpose(1,2).contiguous()
    op.high=arrange(op.high)
    op.low=arrange(op.low)
    op.scale=op.scale.view(op.k//128,op.n//256,256).transpose(0,1).contiguous()
