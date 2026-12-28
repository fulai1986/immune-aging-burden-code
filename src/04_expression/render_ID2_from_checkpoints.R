#!/usr/bin/env Rscript
suppressPackageStartupMessages({library(ggplot2); library(patchwork); library(svglite)})
out <- normalizePath(dirname(sub('--file=', '', commandArgs(FALSE)[grep('--file=', commandArgs(FALSE))][1])), mustWork=TRUE)
subtypes <- c('CD8 Naive','CD8 TEM')
colors <- c('CD8 Naive'='#4F81BD','CD8 TEM'='#D95F63')
donor <- read.delim(file.path(out,'ID2_donor_level_plot_data.tsv'), stringsAsFactors=FALSE, check.names=FALSE)
effect <- read.delim(file.path(out,'ID2_IAA_effect_summary.tsv'), stringsAsFactors=FALSE, check.names=FALSE)
stopifnot(nrow(effect)==2L, all(effect$gene_id=='ENSG00000115738'), all(effect$gene_name=='ID2'))
pred_list <- list()
for (st in subtypes) {
  cp <- readRDS(file.path(out,paste0('ID2_fit_checkpoint_',gsub('[^A-Za-z0-9]+','_',st),'.rds')))
  stopifnot(cp$subtype==st, cp$gene_id=='ENSG00000115738')
  X <- cp$design
  b <- cp$coefficients
  stopifnot(all(names(b)==colnames(X)))
  cov_nat <- solve(crossprod(X, X * (cp$fitted_mu/(1+(cp$dispersion/cp$average_ql_dispersion)*cp$fitted_mu)))) * cp$s2_post
  dimnames(cov_nat) <- list(colnames(X),colnames(X))
  d <- donor[donor$subtype==st,]
  rr <- effect[effect$subtype==st,]
  sex_levels <- sort(unique(as.character(d$sex)))
  pool_levels <- sort(unique(as.character(d$pool)))
  sex_ref <- as.character(rr$sex_reference)
  pool_ref <- as.character(rr$pool_reference)
  age_ref <- rr$age_reference
  xr <- range(d$IAA_years)
  grid <- data.frame(IAA10=seq(xr[1]/10,xr[2]/10,length.out=200),age=age_ref,
    sex=factor(sex_ref,levels=sex_levels),pool=factor(pool_ref,levels=pool_levels))
  contrasts <- attr(X,'contrasts')
  Xnew <- model.matrix(~ IAA10 + age + sex + pool,data=grid,contrasts.arg=contrasts)
  Xnew <- Xnew[,colnames(X),drop=FALSE]
  eta <- as.numeric(Xnew %*% b)
  se_eta <- sqrt(pmax(0,rowSums((Xnew %*% cov_nat)*Xnew)))
  p <- data.frame(subtype=st,IAA_years=grid$IAA10*10,
    predicted_log2_CPM=log2(1e6)+eta/log(2),
    lower_log2_CPM=log2(1e6)+(eta-1.96*se_eta)/log(2),
    upper_log2_CPM=log2(1e6)+(eta+1.96*se_eta)/log(2),
    age_reference=age_ref,sex_reference=sex_ref,pool_reference=pool_ref)
  nuisance <- setdiff(colnames(X),c('(Intercept)','IAA10'))
  b_adj <- b[c('(Intercept)','IAA10')]
  vc_adj <- cov_nat[c('(Intercept)','IAA10'),c('(Intercept)','IAA10'),drop=FALSE]
  X_adj <- cbind('(Intercept)'=1,IAA10=grid$IAA10)
  p$adjusted_response_fit <- log2(1e6)+as.numeric(X_adj %*% b_adj)/log(2)
  se_adj <- sqrt(pmax(0,rowSums((X_adj %*% vc_adj)*X_adj)))/log(2)
  p$adjusted_response_lower <- p$adjusted_response_fit-1.96*se_adj
  p$adjusted_response_upper <- p$adjusted_response_fit+1.96*se_adj
  pred_list[[st]] <- p
}
pred <- do.call(rbind,pred_list)
write.table(pred,file.path(out,'ID2_model_prediction_data.tsv'),sep='\t',quote=FALSE,row.names=FALSE)

font <- 'Arial'
common_x <- range(donor$IAA_years)
common_y <- range(c(donor$ID2_log2_normalized_CPM,pred$lower_log2_CPM,pred$upper_log2_CPM,
                    donor$ID2_covariate_adjusted_log2_CPM,pred$adjusted_response_lower,pred$adjusted_response_upper))
y_pad <- diff(common_y)*.06; common_y <- common_y+c(-y_pad,y_pad)
make_panel <- function(st,adjusted=FALSE) {
  d <- donor[donor$subtype==st,]; p <- pred[pred$subtype==st,]; r <- effect[effect$subtype==st,]
  col <- colors[[st]]
  label <- paste(sprintf('β / 10 IAA years = %+.3f',r$continuous_beta_IAA10),
    sprintf('Global FDR = %.3g',r$continuous_FDR_global),sprintf('n = %d donors',r$n_donors),
    sprintf('Extreme-group log₂FC = %+.3f',r$extreme_logFC),sep='\n')
  y <- if(adjusted) 'ID2 covariate-adjusted expression (log₂ CPM)' else 'ID2 expression (log₂ normalized CPM)'
  if(st=='CD8 TEM') y <- NULL
  if(!adjusted) {
    ggplot(d,aes(IAA_years,ID2_log2_normalized_CPM))+
      geom_ribbon(data=p,aes(x=IAA_years,ymin=lower_log2_CPM,ymax=upper_log2_CPM),inherit.aes=FALSE,fill=col,alpha=.18)+
      geom_point(color=col,size=.65,alpha=.42)+
      geom_line(data=p,aes(x=IAA_years,y=predicted_log2_CPM),inherit.aes=FALSE,color=col,linewidth=.8)+
      labs(title=st,x='Immune age acceleration (years)',y=y)+
      annotate('label',x=common_x[2]-1,y=common_y[2]-.05*diff(common_y),label=label,hjust=1,vjust=1,size=2.6,fill='white',alpha=.9,lineheight=1.08)+
      coord_cartesian(xlim=common_x,ylim=common_y,clip='on')+
      theme_classic(base_size=8.5,base_family=font)+theme(plot.title=element_text(face='bold',size=10,hjust=.5),axis.title=element_text(face='bold',size=8.5),axis.text=element_text(color='#24292e',size=7.5),axis.ticks=element_line(linewidth=.35),axis.line=element_line(linewidth=.4),plot.margin=margin(4,5,4,5))
  } else {
    ggplot(d,aes(IAA_years,ID2_covariate_adjusted_log2_CPM))+
      geom_ribbon(data=p,aes(x=IAA_years,ymin=adjusted_response_lower,ymax=adjusted_response_upper),inherit.aes=FALSE,fill=col,alpha=.18)+
      geom_point(color=col,size=.65,alpha=.42)+
      geom_line(data=p,aes(x=IAA_years,y=adjusted_response_fit),inherit.aes=FALSE,color=col,linewidth=.8)+
      labs(title=st,x='Immune age acceleration (years)',y=y)+
      annotate('label',x=common_x[2]-1,y=common_y[2]-.05*diff(common_y),label=label,hjust=1,vjust=1,size=2.6,fill='white',alpha=.9,lineheight=1.08)+
      coord_cartesian(xlim=common_x,ylim=common_y,clip='on')+
      theme_classic(base_size=8.5,base_family=font)+theme(plot.title=element_text(face='bold',size=10,hjust=.5),axis.title=element_text(face='bold',size=8.5),axis.text=element_text(color='#24292e',size=7.5),axis.ticks=element_line(linewidth=.35),axis.line=element_line(linewidth=.4),plot.margin=margin(4,5,4,5))
  }
}
fig_a <- make_panel('CD8 Naive')+make_panel('CD8 TEM')+plot_layout(ncol=2)
fig_b <- make_panel('CD8 Naive',TRUE)+make_panel('CD8 TEM',TRUE)+plot_layout(ncol=2)
width <- 180/25.4; height <- 92/25.4
for (obj in list(list(fig_a,'ID2_continuous_IAA_two_L2'),list(fig_b,'ID2_continuous_IAA_two_L2_adjusted_response'))) {
  ggsave(file.path(out,paste0(obj[[2]],'.svg')),obj[[1]],width=width,height=height,device=svglite::svglite,bg='white')
  ggsave(file.path(out,paste0(obj[[2]],'.pdf')),obj[[1]],width=width,height=height,device='pdf',bg='white')
  ggsave(file.path(out,paste0(obj[[2]],'.png')),obj[[1]],width=width,height=height,dpi=600,bg='white')
}
cat('Rendered corrected IAA10 grid and figures.\n')
