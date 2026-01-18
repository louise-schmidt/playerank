from playerank.features import qualityFeatures,relativeAggregation,goalScoredFeatures
from playerank.models import Weighter

qualityFeat = qualityFeatures.qualityFeatures()
quality= qualityFeat.createFeature(events_path = 'data/events/*.json',
                        players_file='data/players.json' ,entity = 'team')
gs=goalScoredFeatures.goalScoredFeatures()
goals=gs.createFeature('data/matches/*.json')

#merging of quality features and goals scored
aggregation = relativeAggregation.relativeAggregation()
aggregation.set_features([quality,goals])
df = aggregation.aggregate(to_dataframe = True)

weighter = Weighter.Weighter(label_type='w-dl')
output_path = "pesos_nogol.json"
weighter.fit(df, target = 'Shot-Shot-accurate',  var_threshold = 0.02,filename=output_path)
print ("features weights stored in %s"%output_path)
