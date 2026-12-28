suppressPackageStartupMessages(library(ggplot2));suppressPackageStartupMessages(library(patchwork))
d<-read.delim('__WORK__/onek/results/aucell_l2/age_prediction_12composition_9state/model_summary_all_six.tsv');d<-d[d$split_type=='age_sex_stratified'&d$model!='Mean age baseline',]
ord<-c('SVR (RBF)','XGBoost','Gradient boosting','Random forest','Elastic Net','Ridge');d<-d[match(ord,d$model),];d$y<-6:1;d$col<-ifelse(d$model=='XGBoost','#0B9999','#8799A3');d$bold<-d$model=='XGBoost';d$lab_mae<-sprintf('%.2f',d$mae);d$lab_r2<-sprintf('%.2f',d$r2)
common<-theme_minimal(base_size=12)+theme(panel.grid.major.y=element_blank(),panel.grid.minor=element_blank(),panel.grid.major.x=element_line(color='#D4DADF',linetype='dashed',linewidth=.55),axis.title.y=element_blank(),axis.text.y=element_text(color='#13191D',size=11),axis.text.x=element_text(color='#151A1E',size=10),axis.ticks.y=element_blank(),plot.title=element_blank(),plot.margin=margin(8,16,8,8),panel.background=element_rect(fill='white',color=NA))
make_panel<-function(metric,label,xmin,xmax,breaks,header){
 d$x<-d[[metric]];d$lab<-d[[label]];pad<-(xmax-xmin)*.09
 ggplot(d,aes(x=x,y=y))+annotate('rect',xmin=-Inf,xmax=Inf,ymin=4.58,ymax=5.42,fill='#EAF6F5',color=NA)+
 geom_segment(aes(x=xmin,xend=x,yend=y,color=col),linewidth=1.35)+geom_point(aes(color=col),size=3.6)+
 geom_text(aes(x=x+pad*.28,label=lab),hjust=0,fontface='bold',size=3.8,color='#111111')+
 scale_color_identity()+scale_x_continuous(limits=c(xmin,xmax),breaks=breaks,expand=c(0,0))+scale_y_continuous(limits=c(.45,7.45),breaks=6:1,labels=ord,position='left')+
 annotate('label',x=(xmin+xmax)/2,y=7.04,label=header,size=4.1,fontface='bold',color='#16344D',fill='#E4EFF8',linewidth=0,label.r=unit(.16,'lines'),label.padding=unit(.28,'lines'))+
 labs(x=if(metric=='mae')'MAE (years)' else expression(R^2))+common
}
p1<-make_panel('mae','lab_mae',8.5,10,c(8.5,9,9.5,10),'Prediction error (MAE, years)')
p2<-make_panel('r2','lab_r2',.46,.58,seq(.46,.58,.03),'Explained variance (R²)')+theme(axis.text.y=element_blank())
out<-p1|p2;ggsave('__WORK__/onek/results/aucell_l2/age_prediction_12composition_9state/model_performance_lollipop.png',out,width=11.5,height=5.1,dpi=300,bg='white');ggsave('__WORK__/onek/results/aucell_l2/age_prediction_12composition_9state/model_performance_lollipop.pdf',out,width=11.5,height=5.1,bg='white')
