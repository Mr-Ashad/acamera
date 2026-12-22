#import <Foundation/Foundation.h>
NS_ASSUME_NONNULL_BEGIN
/// AVFoundation reports invalid capture settings by raising Objective-C exceptions, which Swift cannot catch.
/// Returns nil on success, otherwise the reason.
NSString *_Nullable ObjCTry(void (NS_NOESCAPE ^block)(void));
NS_ASSUME_NONNULL_END
